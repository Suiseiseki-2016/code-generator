from transformers import AutoTokenizer
from trl import AutoModelForCausalLMWithValueHead, PPOTrainer, PPOConfig
import torch

# 模型名（Qwen-7B需支持）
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
    # 例如，samples是生成文本的list，返回对应奖励列表
    rewards = []
    for sample in samples:
        # 自定义逻辑给reward，示例为长度为reward
        reward = len(sample)
        rewards.append(reward)
    return rewards

# 载入本地数据集（示例格式为字典列表，包含输入指令或上下文等）
# 例如 dataset = [{"query": "你好的含义是什么？"}...]
dataset = ...

# 对数据进行tokenize，转成batch
def tokenize_fn(examples):
    return tokenizer(examples["query"], padding=True, truncation=True, return_tensors="pt")

tokenized_dataset = [tokenize_fn(example) for example in dataset]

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
