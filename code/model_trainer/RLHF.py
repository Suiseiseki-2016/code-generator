# Adapted PPO training script for fine-tuning a programming assistant model
# Based on the provided code analysis and PPO example, this script integrates
# - Dataset preparation and prompt construction from the first code
# - PPO training loop with PEFT and reward mechanism inspired by the second code
# - Reward function from the first code (using calculate_reward)
# - Model: Using meta-llama/CodeLlama-7b-Instruct-hf as in the first code
# - Fixes for the data loading error: Only keep tensor fields in the dataset, pass extra fields separately to reward_fn
# - Fix for 'code_files' KeyError: Add 'code_files' to query_dict in reward_fn
# - Fix for circular import: Remove any self-import in dataset.py (e.g., 'from code.utils.dataset import HFDataset')

import os
import shutil
import logging
import torch
from tqdm import tqdm  # Added for progress tracking, as in the second code
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)
from trl import (
    PPOConfig,
    PPOTrainer,
    ScriptArguments,
    ModelConfig,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
    AutoModelForCausalLMWithValueHead,  # For PPO model with value head
    create_reference_model,  # For reference model
)
from trl.trainer.utils import SIMPLE_CHAT_TEMPLATE
from datasets import Dataset
from accelerate import PartialState

# Import custom classes from the first code (after fixing dataset.py)
from code.utils.dataset import HFDataset
from code.model_trainer.problem_judgement import calculate_reward

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Enable logging in a Hugging Face Space (as in the first code)
os.environ.setdefault("TRACKIO_SPACE_ID", "trl-trackio")

def validate_token_ids(input_ids, tokenizer):
    """Validate token IDs are within valid range and clamp if necessary"""
    vocab_size = tokenizer.vocab_size
    if not input_ids.numel():
        return input_ids
    
    min_val = input_ids.min().item()
    max_val = input_ids.max().item()
    
    if min_val < 0 or max_val >= vocab_size:
        logger.warning(f"Invalid token IDs detected: min={min_val}, max={max_val}, vocab_size={vocab_size}")
        input_ids = torch.clamp(input_ids, min=0, max=vocab_size-1)
        logger.info(f"Clamped token IDs to valid range: min={input_ids.min().item()}, max={input_ids.max().item()}")
    
    return input_ids

def print_number_of_trainable_model_parameters(model):
    """Print the number of trainable and all model parameters (from the second code)"""
    trainable_model_params = 0
    all_model_params = 0
    for _, param in model.named_parameters():
        all_model_params += param.numel()
        if param.requires_grad:
            trainable_model_params += param.numel()
    print(f"\ntrainable model parameters: {trainable_model_params}\nall model parameters: {all_model_params}\npercentage of trainable model parameters: {100 * trainable_model_params / all_model_params:.2f}%\n")

if __name__ == "__main__":
    # Hardcoded arguments (adapted from the first code)
    script_args = ScriptArguments(
        dataset_name=None,
        dataset_config=None,
        dataset_train_split="train",
    )
    training_args = PPOConfig(
        output_dir="./ppo_output",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=1.41e-5,
        total_episodes=1000,
        num_ppo_epochs=1,
        num_mini_batches=1,
        missing_eos_penalty=1.0,
        dataset_num_proc=1,
        push_to_hub=False,
        sft_model_path="meta-llama/CodeLlama-7b-Instruct-hf",  # Policy model
        reward_model_path="meta-llama/CodeLlama-7b-Instruct-hf",  # Reward model (can be the same as policy)
    )
    model_args = ModelConfig(
        model_name_or_path="meta-llama/CodeLlama-7b-Instruct-hf",
        trust_remote_code=True,
        dtype="auto",
        attn_implementation=None,
        model_revision=None,
    )

    # Clean output directory (from the first code)
    shutil.rmtree(training_args.output_dir, ignore_errors=True)

    ################
    # Model & Tokenizer with fixes (from the first code)
    ################
    dtype = model_args.dtype if model_args.dtype in ["auto", None] else getattr(torch, model_args.dtype)
    model_kwargs = dict(
        revision=model_args.model_revision,
        attn_implementation=model_args.attn_implementation,
        dtype=dtype,
        trust_remote_code=model_args.trust_remote_code,
    )
    quantization_config = get_quantization_config(model_args)
    if quantization_config is not None:
        model_kwargs["device_map"] = get_kbit_device_map()
        model_kwargs["quantization_config"] = quantization_config

    tokenizer = AutoTokenizer.from_pretrained(
        model_args.model_name_or_path, 
        padding_side="left", 
        trust_remote_code=model_args.trust_remote_code
    )
    
    # Handle special tokens correctly (from the first code)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": "[PAD]"})
    if tokenizer.eos_token is None:
        tokenizer.add_special_tokens({"eos_token": "</s>"})
    if tokenizer.chat_template is None:
        tokenizer.chat_template = SIMPLE_CHAT_TEMPLATE

    logger.info(f"Tokenizer vocab size: {tokenizer.vocab_size}")
    logger.info(f"Tokenizer special tokens: pad={tokenizer.pad_token_id}, eos={tokenizer.eos_token_id}")

    # Load models (adapt PEFT and value head from the second code style)
    peft_config = get_peft_config(model_args)
    if peft_config is not None:
        # Load base model and apply PEFT
        model = AutoModelForCausalLM.from_pretrained(
            training_args.sft_model_path, **model_kwargs
        )
        # Resize if needed
        if len(tokenizer) != model.config.vocab_size:
            model.resize_token_embeddings(len(tokenizer))
        # Add value head for PPO (inspired by the second code)
        ppo_model = AutoModelForCausalLMWithValueHead.from_pretrained(model, **model_kwargs, is_trainable=True)
        print(f'PPO model parameters to be updated (ValueHead included):\n{print_number_of_trainable_model_parameters(ppo_model)}\n')
        
        # Reference model
        ref_model = create_reference_model(ppo_model)
        print(f'Reference model parameters:\n{print_number_of_trainable_model_parameters(ref_model)}\n')
        
        # Reward model (use the same as policy for simplicity, or load separate if needed)
        reward_model = AutoModelForSequenceClassification.from_pretrained(
            training_args.reward_model_path, num_labels=1, **model_kwargs
        )
        if len(tokenizer) != reward_model.config.vocab_size:
            reward_model.resize_token_embeddings(len(tokenizer))
        
        # Value model (same as reward for simplicity, as in the first code)
        value_model = reward_model
    else:
        # Fallback without PEFT
        ppo_model = AutoModelForCausalLM.from_pretrained(
            training_args.sft_model_path, **model_kwargs
        )
        if len(tokenizer) != ppo_model.config.vocab_size:
            ppo_model.resize_token_embeddings(len(tokenizer))
        ref_model = create_reference_model(ppo_model)
        reward_model = AutoModelForSequenceClassification.from_pretrained(
            training_args.reward_model_path, num_labels=1, **model_kwargs
        )
        value_model = reward_model

    ################
    # Dataset preparation (from the first code, with fixes)
    ################
    try:
        dataset = HFDataset.from_directory(
            directory="./std_dataset",
            workspace_root="./",
            strict=False
        )
        logger.info(f"Loaded dataset with {len(dataset)} samples")
    except Exception as e:
        logger.error(f"ERROR: Failed to load dataset: {e}")
        raise

    def preprocess_fn(example):
        import re
        
        # Clean problem description
        description = example['description']
        description = re.sub(r'InputCopy.*?OutputCopy', '', description, flags=re.DOTALL)
        description = re.sub(r'<[^>]+>', '', description)
        description = re.sub(r'Note.*', '', description, flags=re.DOTALL)
        
        # Extract sample tests
        sample_tests = example['sample_tests']
        input_sample = ""
        output_sample = ""
        
        try:
            if 'InputCopy' in sample_tests and 'OutputCopy' in sample_tests:
                input_parts = sample_tests.split('InputCopy')
                if len(input_parts) > 1:
                    output_parts = input_parts[1].split('OutputCopy')
                    if len(output_parts) > 0:
                        input_sample = output_parts[0].strip()
                    if len(output_parts) > 1:
                        output_text = output_parts[1].split('InputCopy')[0].strip()
                        output_sample = output_text
            elif 'Input:' in sample_tests or 'Output:' in sample_tests:
                if 'Input:' in sample_tests:
                    input_part = sample_tests.split('Input:')[1].split('Output:')[0].strip()
                    input_sample = input_part
                if 'Output:' in sample_tests:
                    output_part = sample_tests.split('Output:')[1].split('Input:')[0].strip()
                    output_sample = output_part
        except Exception as e:
            logger.warning(f"Error parsing sample tests: {e}")
            input_sample = ""
            output_sample = ""

        # Prompt construction (from the first code)
        prompt = (
            "You are an expert programming assistant specialized in competitive programming. "
            "Solve the following problem and generate a concise C++ solution with detailed comments.\n\n"
            
            "## Problem Title ##\n"
            f"{example['title']}\n\n"
            
            "## Problem Description ##\n"
            f"{description}\n\n"
            
            "## Input Format ##\n"
            f"{example['input_spec']}\n\n"
            
            "## Output Format ##\n"
            f"{example['output_spec']}\n\n"
            
            "## Sample Test Case ##\n"
            f"Input:\n{input_sample}\n\n"
            f"Expected Output:\n{output_sample}\n\n"
            
            "## Constraints ##\n"
            f"- Time Limit: {example['time_limit']}\n"
            f"- Memory Limit: {example['memory_limit']}\n\n"
            
            "## Solution Requirements ##\n"
            "1. Implement an efficient solution in C++\n"
            "2. Add detailed comments explaining key algorithms\n"
            "3. Include necessary headers and using namespace std\n"
            "4. Ensure solution handles edge cases\n\n"
            
            "## Your Solution ##\n"
        )
        return {"prompt": prompt, **example}  # Keep original fields for reward_fn (but not in final dataset)

    preprocessed_dataset = [preprocess_fn(example) for example in dataset]

    # Store preprocessed examples for reward_fn (list of dicts)
    list_of_examples = preprocessed_dataset

    # Convert to HuggingFace Dataset (only keep 'prompt' for tokenization, remove other fields to avoid tensor issues)
    full_dataset = Dataset.from_dict({"prompt": [item["prompt"] for item in preprocessed_dataset]})

    # Split dataset
    eval_samples = min(100, len(full_dataset) // 10)
    train_dataset = full_dataset.select(range(len(full_dataset) - eval_samples))
    eval_dataset = full_dataset.select(range(len(full_dataset) - eval_samples, len(full_dataset)))
    dataset_text_field = "prompt"

    def prepare_dataset(dataset, tokenizer):
        """Pre-tokenize dataset with validation (only keep tensor fields)"""
        def tokenize(element):
            outputs = tokenizer(
                element[dataset_text_field],
                truncation=True,
                max_length=1024,
                padding=False,
                return_attention_mask=True,
                return_tensors="pt"
            )
            
            input_ids = outputs["input_ids"][0]
            attention_mask = outputs["attention_mask"][0]
            
            # Validate token IDs
            input_ids = validate_token_ids(input_ids, tokenizer)
            
            # Only return tensor fields: input_ids and attention_mask (remove strings to fix batching error)
            return {
                "input_ids": input_ids.tolist(),
                "attention_mask": attention_mask.tolist()
            }

        return dataset.map(
            tokenize,
            batched=False,
            remove_columns=dataset.column_names,  # Remove all, keep only tensors
            num_proc=training_args.dataset_num_proc,
        )

    # Prepare datasets
    with PartialState().local_main_process_first():
        train_dataset = prepare_dataset(train_dataset, tokenizer)
        eval_dataset = prepare_dataset(eval_dataset, tokenizer)

    ################
    # Reward function (from the first code, with fixes)
    ################
    def reward_fn(queries, responses, list_of_examples, batch_start_idx):
        rewards = []
        for i, (query, response) in enumerate(zip(queries, responses)):
            try:
                query_text = tokenizer.decode(query, skip_special_tokens=True) if isinstance(query, torch.Tensor) else query
                response_text = response if isinstance(response, str) else tokenizer.decode(response, skip_special_tokens=True)
                
                # Get example from list using global index
                example_idx = batch_start_idx + i
                original_example = list_of_examples[example_idx]
                query_dict = {
                    'title': original_example.get('title', ''),
                    'description': original_example.get('description', ''),
                    'input_spec': original_example.get('input_spec', ''),
                    'output_spec': original_example.get('output_spec', ''),
                    'sample_tests': original_example.get('sample_tests', ''),
                    'time_limit': original_example.get('time_limit', ''),
                    'memory_limit': original_example.get('memory_limit', ''),
                    'code_files': original_example.get('code_files', ''),  # Add code_files to fix KeyError
                    'full_prompt': query_text
                }
                
                # Clean response_text (extract code block)
                if "```cpp" in response_text and "```" in response_text:
                    code_start = response_text.find("```cpp") + 6
                    code_end = response_text.find("```", code_start)
                    if code_end > code_start:
                        response_text = response_text[code_start:code_end].strip()
                elif "```" in response_text:
                    code_start = response_text.find("```") + 3
                    code_end = response_text.find("```", code_start)
                    if code_end > code_start:
                        response_text = response_text[code_start:code_end].strip()
                
                if len(response_text) > 2000:
                    logger.warning(f"Truncating long response (len={len(response_text)})")
                    response_text = response_text[:2000]
                
                reward = calculate_reward(query_dict, response_text)
                rewards.append(float(reward))
                
            except Exception as e:
                logger.error(f"Error in reward_fn for sample {batch_start_idx + i}: {e}")
                rewards.append(0.0)
        return rewards

    ################
    # Training with enhanced safety (adapted from the first code, with tqdm from the second)
    ################
    trainer = PPOTrainer(
        args=training_args,
        processing_class=tokenizer,
        model=ppo_model,
        ref_model=ref_model,
        reward_model=reward_model,
        value_model=value_model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
    )

    # Custom training loop with tqdm for progress and global batch index tracking
    global_batch_idx = 0
    for epoch in tqdm(range(training_args.num_ppo_epochs), desc="Training Epochs"):
        for batch_idx, batch in enumerate(tqdm(trainer.get_train_dataloader(), desc="Batches", leave=False)):
            try:
                queries = batch["input_ids"]
                attention_mask = batch["attention_mask"]
                
                # Validate token IDs
                queries = validate_token_ids(queries, tokenizer)
                
                # Generate responses
                with torch.no_grad():
                    generated = ppo_model.generate(
                        input_ids=queries,
                        attention_mask=attention_mask,
                        max_new_tokens=512,  # Increased for longer code responses
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        do_sample=True,
                        top_p=0.8,
                        temperature=0.7,
                    )
                    responses = generated[:, queries.shape[1]:]
                
                # Decode responses and queries
                decoded_responses = [tokenizer.decode(r, skip_special_tokens=True) for r in responses]
                decoded_queries = [tokenizer.decode(q, skip_special_tokens=True) for q in queries]
                
                # Calculate rewards (use global_batch_idx to index into list_of_examples)
                rewards = reward_fn(decoded_queries, decoded_responses, list_of_examples, global_batch_idx)
                
                # Training step
                stats = trainer.step(queries, responses, rewards)
                trainer.log_stats(stats, batch, rewards)
                
                torch.cuda.empty_cache()
                logger.info(f"Epoch {epoch}, Batch {batch_idx}: Avg Reward: {np.mean(rewards):.4f}")
                
                # Increment global batch index
                global_batch_idx += len(queries)
            
            except Exception as e:
                logger.error(f"Error in training batch {batch_idx}: {e}")
                continue

    # Save model
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)

    logger.info("Generating sample completions...")
    trainer.generate_completions()
