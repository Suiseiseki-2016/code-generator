from pathlib import Path
from typing import Optional, Dict
from dotenv import dotenv_values

def load_env_file_to_dict(env_file_path: Optional[str] = None) -> Dict[str, str]:
    """
    读取 .env 文件并将内容放入一个 Dict[str, str] 中

    Args:
        env_file_path: .env 文件路径，默认为项目根目录下的 .env 文件

    Returns:
        dict: 包含 .env 文件内容的字典
    """
    if env_file_path is None:
        # 默认查找项目根目录下的 .env 文件
        current_dir = Path(__file__).parent
        project_root = current_dir.parent.parent  # 从 code/utils/ 回到项目根目录
        env_file_path = project_root / ".env"
    else:
        env_file_path = Path(env_file_path)

    # 使用 python-dotenv 读取 .env 文件内容到字典
    env_dict = dotenv_values(dotenv_path=env_file_path)
    return dict(env_dict)

env_dict = load_env_file_to_dict()

if __name__ == "__main__":
    print (env_dict)