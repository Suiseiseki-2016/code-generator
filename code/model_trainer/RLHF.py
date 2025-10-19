import torch
# 导入 trl 专用的模型类，它会自动添加 Value Head
from trl import AutoModelForCausalLMWithValueHead, PPOTrainer, PPOConfig
from transformers import AutoTokenizer, AutoModelForCausalLM
# 假设这些工具类已存在
from code.utils.dataset import HFDataset
from code.model_trainer.problem_judgement import calculate_reward

# 检查是否有可用的 GPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# 1. 加载数据集 (保持不变)
# 注意：在实际训练中，需要确保 problem_data 是一个可以被 tokenizer 接受的字符串列表
try:
    dataset = HFDataset.from_directory(
        directory="./std_dataset",  # 数据集目录
        workspace_root="./",        # 工作区根目录
        strict=False,
        streaming=True              # 流式模式
    ).with_format("torch") # 转换为 PyTorch tensor 格式
except Exception as e:
    print(f"WARNING: Could not load dataset. Using mock data for demonstration. Error: {e}")
    # 模拟数据结构以便代码可以运行
    dataset = iter([
        {"problem_data": ["Write a Python function to compute the Fibonacci sequence up to n."], "usr_code": ["def fib(n): pass"], "input_ids": torch.tensor([[101, 102, 103]])},
        {"problem_data": ["Implement a sorting algorithm."], "usr_code": ["def sort(arr): pass"], "input_ids": torch.tensor([[104, 105, 106]])}
    ])


# 2. 加载模型和分词器 (关键修改：使用 AutoModelForCausalLMWithValueHead)
model_name = "gpt2"
# 使用 trl 的专有模型类，它会自动添加 Value Head
model = AutoModelForCausalLMWithValueHead.from_pretrained(model_name).to(device)

tokenizer = AutoTokenizer.from_pretrained(model_name)
# 为 gpt2 模型设置 padding token (PPOTrainer 推荐)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# 3. 准备 PPO 配置 (保持不变)
ppo_config = PPOConfig(
    batch_size=2, # 调整为较小的值，以适应内存限制和 mock data
    mini_batch_size=1,
    num_ppo_epochs=3,
    learning_rate=1.41e-5,
    gamma=1,
    lam=0.95,
    cliprange=0.2,
    cliprange_value=0.2,
    vf_coef=0.1,
)

# 4. 初始化 PPOTrainer (保持不变)
ppo_trainer = PPOTrainer(
    model=model,
    config=ppo_config,
    tokenizer=tokenizer,
)

# 5. 定义奖励函数 (假设 calculate_reward 已实现)
def reward_fn(problem_data, usr_code):
    # 模拟奖励计算，您需要替换为实际的 calculate_reward
    if "Fibonacci" in problem_data and "def fib" in usr_code:
        reward = 1.0  # 假设这是一个成功的代码
    elif "sorting" in problem_data:
        reward = 0.5  # 假设这是一个部分成功的代码
    else:
        reward = 0.1
        
    # 实际的 calculate_reward 应该在这里被调用:
    # reward, _ = calculate_reward(problem_data, usr_code)
    
    # 奖励值必须是 Tensor 形式，且形状为 (batch_size,)
    return torch.tensor([reward], dtype=torch.float32).to(ppo_trainer.current_device)

# 6. 训练循环 (PPO 核心步骤)
# 假设我们只需要运行 N 个训练批次
NUM_TRAINING_BATCHES = 5 

print("Starting PPO Training Loop...")
for i, batch in enumerate(dataset):
    if i >= NUM_TRAINING_BATCHES:
        break

    # 1. 编码 Prompt (Query)
    # 确保 problem_data 是一个列表，且 transfer 到正确的设备
    problem_list = batch["problem_data"] if isinstance(batch["problem_data"], list) else [batch["problem_data"]]
    
    inputs = tokenizer(problem_list, return_tensors="pt", padding=True, truncation=True).to(device)
    query_tensors = inputs['input_ids']
    
    # 2. 从策略模型中生成 Response (代码)
    # ppo_trainer.generate 会处理模型的前向传播
    response_tensors = ppo_trainer.generate(
        query_tensors, 
        max_length=512, 
        do_sample=True, 
        top_k=0, 
        top_p=1.0, 
        pad_token_id=tokenizer.pad_token_id,
        min_length=-1, # 避免 warnings
        return_dict_in_generate=False,
    )
    
    # 解码生成的代码用于奖励计算
    generated_code = [tokenizer.decode(r.squeeze(), skip_special_tokens=True) for r in response_tensors]
    
    # 3. 计算奖励 (Reward/Score)
    # 奖励函数需要对批次中的每个样本计算奖励
    # 注意：这里简化为只对第一个样本计算奖励，您需要扩展以处理整个批次
    scores = reward_fn(problem_list[0], generated_code[0]) # 奖励值必须是 Tensor

    # 4. 调用 ppo_trainer.step 执行 PPO 更新
    # PPO Trainer 期望批量输入 (queries, responses, scores 必须是列表/Tensor)
    try:
        stats = ppo_trainer.step([q for q in query_tensors], [r for r in response_tensors], scores)

        # 打印统计信息
        print(f"Batch {i+1}/{NUM_TRAINING_BATCHES} - KL: {stats['objective/kl']:.4f}, Reward: {scores.mean().item():.4f}")
        # ppo_trainer.log(stats) # 实际环境中 log 可能被禁用或需要特定后端

    except Exception as e:
        print(f"Error during ppo_trainer.step in batch {i}: {e}")
        # 在调试阶段，如果发生错误，可以打印出详细信息，帮助检查形状问题。
        print(f"Query Tensor Shape: {query_tensors.shape}")
        print(f"Response Tensor Shape: {response_tensors.shape}")
        print(f"Scores Shape: {scores.shape}")

# 7. 保存模型
print("PPO Training finished. Saving model...")
ppo_trainer.save_pretrained_ppo("./ppo_trained_model")
tokenizer.save_pretrained("./ppo_trained_model")
print("Model saved to ./ppo_trained_model")
