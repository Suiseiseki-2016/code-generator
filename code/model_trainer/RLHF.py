from transformers import AutoTokenizer
from trl import AutoModelForCausalLMWithValueHead, PPOTrainer, PPOConfig
import torch
from code.utils.dataset import HFDataset
from code.model_trainer.problem_judgement import calculate_reward

model_name = "tencent/Hunyuan-1.8B-Instruct"

# 载入tokenizer和模型
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLMWithValueHead.from_pretrained(model_name)
ref_model = AutoModelForCausalLMWithValueHead.from_pretrained(model_name)

# 设置pad token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
model.config.pad_token_id = tokenizer.eos_token_id

# 训练配置（可以根据需求修改）
config = PPOConfig(
    # model_name=model_name,
    batch_size=2,
    learning_rate=1.41e-5,
    # ppo_epochs=4,
)

# 自定义reward函数
def reward_fn(samples, **kwargs):
    # 使用原始文件中的calculate_reward函数
    rewards = []
    for sample in samples:
        # 注意：这里假设samples是response_text列表
        # 如果需要query_text，需要调整参数传递方式
        reward = calculate_reward("", sample)  # 可能需要传入query_text
        rewards.append(reward)
    return rewards

# 载入本地数据集（使用原始文件中的HFDataset）
try:
    dataset = HFDataset.from_directory(
        directory="./std_dataset",
        workspace_root="./",
        strict=False
    )
    print(f"Loaded dataset with {len(dataset)} samples")
except Exception as e:
    print(f"ERROR: Failed to load dataset: {e}")
    raise

# 对数据进行预处理，拼接字段
def preprocess_fn(example):
    # 拼接字段
    prompt = (
        f"Title: {example['title']}\n"
        f"Time Limit: {example['time_limit']}\n"
        f"Memory Limit: {example['memory_limit']}\n"
        f"Input Specification: {example['input_spec']}\n"
        f"Output Specification: {example['output_spec']}\n"
        f"Sample Tests: {example['sample_tests']}\n"
        f"Description: {example['description']}\n"
        f"Solution: {example['solution'][0]}"  # 假设solution是一个列表，取第一个元素
    )
    return {"prompt": prompt}

# 预处理数据集
preprocessed_dataset = [preprocess_fn(example) for example in dataset]

# 对数据进行tokenize，转成batch
def tokenize_fn(examples):
    return tokenizer(examples["prompt"], padding=True, truncation=True, return_tensors="pt")

tokenized_dataset = [tokenize_fn(example) for example in preprocessed_dataset]

# PPOTrainer初始化
ppo_trainer = PPOTrainer(
    config=config,
    model=model,
    ref_model=ref_model,
    tokenizer=tokenizer,
    dataset=tokenized_dataset,
)

# PPO训练循环示范
for batch in ppo_trainer.dataloader:
    queries = batch["input_ids"]

    # 生成响应
    responses = []
    for query in queries:
        response = ppo_trainer.generate(query.unsqueeze(0))
        responses.append(tokenizer.decode(response[0], skip_special_tokens=True))

    # 计算奖励
    rewards = reward_fn(responses)

    # 执行PPO step
    stats = ppo_trainer.step(queries, responses, rewards)

    # 输出日志信息
    ppo_trainer.log_stats(stats, batch, rewards)
