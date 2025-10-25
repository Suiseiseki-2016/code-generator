# Adapted PPO training script for local use with inline parameters and custom reward function.
# - No CLI: Parameters are hardcoded.
# - Model: "tencent/Hunyuan-1.8B-Instruct".
# - Dataset: Local "./std_dataset".
# - Reward: Uses your custom 'calculate_reward' function instead of reward_model.

import os
import shutil

import torch
from accelerate import PartialState
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

from trl import (
    PPOConfig,
    PPOTrainer,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)
from trl.trainer.utils import SIMPLE_CHAT_TEMPLATE

# Import your custom classes
from code.utils.dataset import HFDataset
from code.model_trainer.problem_judgement import calculate_reward
from datasets import Dataset

# Hardcoded parameters
model_name = "tencent/Hunyuan-1.8B-Instruct"
sft_model_path = model_name
reward_model_path = model_name  # Placeholder (not used for rewards)
output_dir = "./ppo_output"
dataset_directory = "./std_dataset"
per_device_train_batch_size = 2
gradient_accumulation_steps = 1
learning_rate = 1.41e-5
total_episodes = 1000  # Adjust as needed
num_ppo_epochs = 1
num_mini_batches = 1
missing_eos_penalty = 1.0
dataset_num_proc = 1
push_to_hub = False
trust_remote_code = True
dtype = "auto"
attn_implementation = None
model_revision = None
quantization_config = None

# Remove output_dir if exists
shutil.rmtree(output_dir, ignore_errors=True)

################
# Model & Tokenizer
################
tokenizer = AutoTokenizer.from_pretrained(
    model_name, padding_side="left", trust_remote_code=trust_remote_code
)
tokenizer.add_special_tokens({"pad_token": "[PAD]"})
if tokenizer.chat_template is None:
    tokenizer.chat_template = SIMPLE_CHAT_TEMPLATE

# Placeholder models (required by PPOTrainer, but rewards will be computed manually)
value_model = AutoModelForSequenceClassification.from_pretrained(
    reward_model_path, trust_remote_code=trust_remote_code, num_labels=1
)
reward_model = AutoModelForSequenceClassification.from_pretrained(
    reward_model_path, trust_remote_code=trust_remote_code, num_labels=1
)
policy = AutoModelForCausalLM.from_pretrained(
    sft_model_path, trust_remote_code=trust_remote_code
)

peft_config = get_peft_config(None)  # Assuming no PEFT
if peft_config is None:
    ref_policy = AutoModelForCausalLM.from_pretrained(
        sft_model_path, trust_remote_code=trust_remote_code
    )
else:
    ref_policy = None

################
# Dataset
################
# Load and preprocess local dataset
try:
    dataset = HFDataset.from_directory(
        directory=dataset_directory,
        workspace_root="./",
        strict=False
    )
    print(f"Loaded dataset with {len(dataset)} samples")
except Exception as e:
    print(f"ERROR: Failed to load dataset: {e}")
    raise

def preprocess_fn(example):
    prompt = (
        f"Title: {example['title']}\n"
        f"Time Limit: {example['time_limit']}\n"
        f"Memory Limit: {example['memory_limit']}\n"
        f"Input Specification: {example['input_spec']}\n"
        f"Output Specification: {example['output_spec']}\n"
        f"Sample Tests: {example['sample_tests']}\n"
        f"Description: {example['description']}\n"
        f"Solution: {'\n'.join(str(item) for item in example['solution'])}"
    )
    return {"prompt": prompt}

preprocessed_dataset = [preprocess_fn(example) for example in dataset]

def tokenize_fn(examples):
    return tokenizer(examples["prompt"], padding=False, return_tensors="pt")

tokenized_dataset = [tokenize_fn(example) for example in preprocessed_dataset]

full_dataset = Dataset.from_dict({
    key: [item[key] for item in tokenized_dataset]
    for key in tokenized_dataset[0].keys()
})

eval_samples = min(100, len(full_dataset) // 10)
train_dataset = full_dataset.select(range(len(full_dataset) - eval_samples))
eval_dataset = full_dataset.select(range(len(full_dataset) - eval_samples, len(full_dataset)))

################
# Training Config
################
training_args = PPOConfig(
    output_dir=output_dir,
    per_device_train_batch_size=per_device_train_batch_size,
    gradient_accumulation_steps=gradient_accumulation_steps,
    learning_rate=learning_rate,
    total_episodes=total_episodes,
    num_ppo_epochs=num_ppo_epochs,
    num_mini_batches=num_mini_batches,
    missing_eos_penalty=missing_eos_penalty,
    dataset_num_proc=dataset_num_proc,
    push_to_hub=push_to_hub,
)

################
# Custom Reward Function (Using your calculate_reward)
################
def reward_fn(queries, responses):
    """
    Custom reward function using calculate_reward.
    - queries: List of query strings (decoded prompts).
    - responses: List of response strings (decoded generated text).
    Returns: List of float rewards.
    """
    rewards = []
    for query, response in zip(queries, responses):
        # Decode queries if needed (assuming they are strings or need decoding)
        query_text = tokenizer.decode(query, skip_special_tokens=True) if isinstance(query, torch.Tensor) else query
        response_text = response if isinstance(response, str) else tokenizer.decode(response, skip_special_tokens=True)
        reward = calculate_reward(query_text, response_text)  # Your custom function
        rewards.append(float(reward))  # Ensure float
    return rewards

################
# Training with Custom Loop (to use custom rewards)
################
trainer = PPOTrainer(
    args=training_args,
    processing_class=tokenizer,
    model=policy,
    ref_model=ref_policy,
    reward_model=reward_model,  # Placeholder (not used)
    value_model=value_model,    # Placeholder (not used)
    train_dataset=train_dataset,
    eval_dataset=eval_dataset,
    peft_config=peft_config,
)

# Custom training loop (replaces trainer.train() to inject custom rewards)
for epoch in range(training_args.num_ppo_epochs):
    for batch in trainer.get_train_dataloader():
        queries = batch["input_ids"]  # Raw input_ids
        # Generate responses
        responses = trainer.generate(queries, return_prompt=False)  # Adjust params if needed
        decoded_responses = [tokenizer.decode(r, skip_special_tokens=True) for r in responses]
        # Decode queries for reward calculation
        decoded_queries = [tokenizer.decode(q, skip_special_tokens=True) for q in queries]
        # Compute rewards using custom function
        rewards = reward_fn(decoded_queries, decoded_responses)
        # PPO step
        stats = trainer.step(queries, responses, rewards)
        trainer.log_stats(stats, batch, rewards)
        print(f"Epoch {epoch}, Rewards: {rewards[:5]}...")  # Log sample rewards

# Save model
trainer.save_model(output_dir)
if push_to_hub:
    trainer.push_to_hub()

trainer.generate_completions()
