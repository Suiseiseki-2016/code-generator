import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from trl import PPOConfig, PPOTrainer, set_seed
from trl.core import LengthSampler
from code.model_trainer.problem_judgement import ProblemJudge

# 假设你已经定义了 ProblemJudge 类

# 1. 加载预训练模型和分词器
model_name = "Salesforce/codet5p-220m-py" # 假设使用 CodeT5
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)
model_ref = AutoModelForCausalLM.from_pretrained(model_name)

# 为确保生成代码的正确性，我们需要添加必要的特殊标记
tokenizer.add_special_tokens({'pad_token': '[PAD]'})
model.resize_token_embeddings(len(tokenizer))
model_ref.resize_token_embeddings(len(tokenizer))

# 2. 准备问题数据并初始化评测器
# 这里只使用一个问题数据作为例子
problem_data = {
    # 你的 JSON 数据
    "problem_id": "1007/A",
    "title": "A. Reorder the Array",
    "difficulty": "Medium",
    "category": "Algorithm",
    "time_limit": "time limit per test2 seconds",
    "memory_limit": "memory limit per test256 megabytes",
    "input_spec": "...", # 完整地填入你的 JSON 内容
    "output_spec": "...",
    "sample_tests": "...",
    "description": "...",
    "code_files": {
        "standard_solution": [{
            "code": "/* Java solution code goes here */",
            "language": "java"
        }]
    },
    "solution": "..."
}

# 实例化你的评测器
judge_system = ProblemJudge(problem_data)

# 3. 设置 PPO 训练配置
config = PPOConfig(
    learning_rate=1.41e-5,
    batch_size=4,
    ppo_epochs=4,
    mini_batch_size=1,
)

# 4. 初始化 PPO Trainer
ppo_trainer = PPOTrainer(config, model, model_ref, tokenizer)

# 5. 定义数据生成和训练循环
# 这里我们用问题的 title 和 description 作为输入
prompt_text = (
    f"Title: {problem_data['title']}\n"
    f"Description: {problem_data['description']}\n"
    f"Task: Generate a Python solution that solves the problem."
)
problem_tensors = [tokenizer.encode(prompt_text, return_tensors="pt")]

# 训练循环
for episode in range(100):
    # a. 模型生成代码
    response_tensors = []
    for problem_tensor in problem_tensors:
        response = ppo_trainer.generate(
            problem_tensor.to(model.device),
            max_new_tokens=256,
            do_sample=True,
            top_k=0.0,
            top_p=1.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id
        )
        response_tensors.append(response.squeeze())
    
    # b. 解码生成的代码
    generated_codes = [tokenizer.decode(t, skip_special_tokens=True) for t in response_tensors]
    
    # c. 评测并计算奖励
    rewards = []
    for code in generated_codes:
        # 这里需要将生成的 Python 代码转换为 Java 格式，或者修改模型生成 Java 代码
        # 为了简化，我们假设模型生成的是 Python，而评测系统可以处理它
        # 在你的真实系统中，你需要确保语言匹配
        
        # 假设你有一个方法来调用评测系统
        reward = judge_system.judge(problem_id="1007/A", generated_code=code)
        rewards.append(torch.tensor(reward, device=model.device))

    # d. PPO 更新
    ppo_trainer.step(problem_tensors, response_tensors, rewards)

    print(f"Episode {episode}, Average Reward: {sum(rewards) / len(rewards)}")

# 6. 保存最终模型
ppo_trainer.save_pretrained_model("./rlhf_final_model")