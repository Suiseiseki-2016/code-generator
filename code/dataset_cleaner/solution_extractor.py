#!/usr/bin/env python3
"""
Solution Extractor for Dataset Processing

Simple iterator for dataset contents, and save processed results.
"""

import json
import sys
from pathlib import Path
from typing import Dict, Any, Generator, Optional
from code.utils.llm_extractor import solution_extractor


def iterate_dataset(dataset_dir: str) -> Generator[Dict[str, Any], None, None]:
    """
    遍历数据集中的所有内容。
    
    Args:
        dataset_dir: 数据集目录路径
        
    Yields:
        包含问题、解决方案和文件信息的字典
    """
    dataset_path = Path(dataset_dir)
    
    if not dataset_path.exists():
        return
    
    # 遍历所有batch JSON文件
    for json_file in sorted(dataset_path.glob("wenjiajia_batch_*.json")):
        try:
            with open(json_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
        except Exception:
            continue
        
        # 遍历文件中的问题
        if 'problems' in data:
            for problem in data['problems']:
                # 遍历问题中的解决方案
                if 'solutions' in problem:
                     solution_contents = []
                     for sol in problem['solutions']:
                         # solution_extractor需要两个参数：problem_title和solution_content
                         problem_title = problem.get("title", "")
                         solution_content = sol.get("content", "")
                         
                         try:
                             # 记录原始输入
                            #  print(f"原始输入: problem_title='{problem_title}', solution_content='{solution_content}'", file=sys.stderr)
                             
                             extracted_content = solution_extractor(problem_title, solution_content)
                             
                             # 记录LLM原始返回结果
                            #  print(f"LLM原始返回: {extracted_content}", file=sys.stderr)
                             
                             if not extracted_content:
                                 print(f"未提取到内容: problem_title={problem_title}", file=sys.stderr)
                             solution_contents.append(extracted_content)
                            #  print(f"当前solution_contents: {solution_contents}", file=sys.stderr)
                         except Exception as e:
                             print(f"提取solution时出错: {e}", file=sys.stderr)
                             solution_contents.append("")  # 添加空字符串作为fallback
                     
                     # 删除原有solutions域，加入新的solution域
                     problem.pop('solutions', None)
                     problem['solution'] = solution_contents

                     # 把处理后的problem放入新的dataset中
                     yield problem


def save_processed_dataset(dataset_dir: str, output_path: str, batch_size: int = 100):
    """
    处理数据集并将结果实时保存到指定文件，达到批次大小时切换文件。
    
    Args:
        dataset_dir: 数据集目录路径
        output_path: 输出文件路径
        batch_size: 每批处理的问题数量（默认100）
    """
    processed = []
    batch_count = 1
    current_batch_path = output_path.replace(".json", f"_batch_{batch_count}.json")
    
    # 删除目标文件（如果存在）
    if Path(current_batch_path).exists():
        Path(current_batch_path).unlink()
    
    for problem in iterate_dataset(dataset_dir):
        # 实时写入当前问题
        with open(current_batch_path, 'a', encoding='utf-8') as f:
            json.dump([problem], f, ensure_ascii=False, indent=2)
            f.write("\n")
        
        # 记录已处理的问题
        processed.append(problem)
        
        # 达到批次大小时切换到新文件
        if len(processed) >= batch_size:
            batch_count += 1
            current_batch_path = output_path.replace(".json", f"_batch_{batch_count}.json")
            processed = []  # 清空当前批次
            
            # 删除新批次文件（如果存在）
            if Path(current_batch_path).exists():
                Path(current_batch_path).unlink()


# 示例使用
if __name__ == '__main__':
    print("开始遍历数据集...", file=sys.stderr)

    # 保存处理后的数据
    output_file = 'dataset/processed_solutions.json'
    save_processed_dataset('dataset/solution_datasets', output_file)
    print(f"处理后的数据已保存到 {output_file}", file=sys.stderr)

    # 遍历所有内容并打印前5个
    count = 0
    for item in iterate_dataset('dataset/solution_datasets'):
        count += 1
        # 兼容原有字段名
        problem_id = item.get('problem_id') or item.get('id')
        problem_title = item.get('problem_title') or item.get('title')
        solution_id = item.get('solution_id') or (item['solution'][0].get('id') if isinstance(item.get('solution'), list) and item['solution'] else None)
        source_file = item.get('source_file') or None
        solution_content = item['solution'][0] if isinstance(item.get('solution'), list) and item['solution'] else None

        print(f"项目 {count}:", file=sys.stderr)
        print(f"  问题ID: {problem_id}", file=sys.stderr)
        print(f"  问题标题: {problem_title}", file=sys.stderr)
        print(f"  解决方案ID: {solution_id}", file=sys.stderr)
        print(f"  源文件: {source_file}", file=sys.stderr)
        print(f"  提取内容长度: {len(solution_content) if solution_content else 0}", file=sys.stderr)
        print("---", file=sys.stderr)
        
        # 只显示前5个项目
        if count >= 5:
            break

    print(f"总共处理了 {count} 个项目", file=sys.stderr)
