import os
import subprocess
from typing import Optional, List


def compile_cpp(
    source_file: str,
    output_file: str,
    include_testlib: bool = True,
    compiler_path: str = "g++",
) -> bool:
    """
    编译 C++ 源代码文件

    :param source_file: 输入的 C++ 源文件路径
    :param output_file: 输出的可执行文件路径
    :param include_dirs: 额外的头文件目录列表
    :param compiler_path: 编译器路径（默认为 g++）
    :return: 编译是否成功
    """
    if not os.path.exists(source_file):
        print(f"Error: Source file not found: {source_file}")
        return False

    # 构建编译命令
    command = [compiler_path, source_file, "-o", output_file]

    sources_dir = os.environ.get("CODE_GENERATOR_SOURCES", os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "sources"))
    command.extend(["-I", sources_dir])
    if include_testlib:
        command.extend(["-include", "testlib.h"])

    # 添加额外参数
    # 如果需要链接 testlib.h，可以手动添加到 include_dirs 参数中

    # 执行编译
    try:
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
        )

        if result.returncode != 0:
            print(f"Compilation failed with error:\n{result.stderr}")
            return False

        print(f"Successfully compiled {source_file} to {output_file}")
        return True

    except Exception as e:
        print(f"Error during compilation: {str(e)}")
        return False


if __name__ == "__main__":
    # 示例用法
    compile_cpp(
        source_file="./tmp/test.cpp",
        output_file="./tmp/test",
        include_dirs=["./sources"],
    )