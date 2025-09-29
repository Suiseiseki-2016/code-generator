from transformers import AutoModelForCausalLM, AutoTokenizer
import subprocess
import os

# 下载模型
def download_model():
    model_name = "qwen3/qwen3-8b"
    local_dir = "./qwen3-8b"
    
    print(f"Downloading model {model_name} to {local_dir}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name)
    model.save_pretrained(local_dir)
    tokenizer.save_pretrained(local_dir)
    print("Model downloaded successfully.")

# 启动 vllm 服务
def start_vllm_server():
    local_dir = "./qwen3-8b"
    command = f"python -m vllm.entrypoints.api_server --model {local_dir} --trust-remote-code"
    
    print(f"Starting vllm server with command: {command}")
    subprocess.Popen(command, shell=True)
    print("vllm server started. Access it at http://localhost:8000")

if __name__ == "__main__":
    download_model()
    start_vllm_server()