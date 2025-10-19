from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import json
import re
from datasets import Dataset, load_dataset, DatasetDict
import os


# ------------------------------
# Utilities (保持不变)
# ------------------------------

_NUM_RE = re.compile(r"(\d+)")

def _natural_key(s: str) -> Tuple:
    """Natural sort key: split numeric chunks for proper ordering."""
    parts: List[Any] = []
    last = 0
    for m in _NUM_RE.finditer(s):
        if m.start() > last:
            parts.append(s[last:m.start()])
        parts.append(int(m.group(0)))
        last = m.end()
    if last < len(s):
        parts.append(s[last:])
    return tuple(parts)

def _ensure_str(param: Any, name: str) -> str:
    if not isinstance(param, str):
        raise TypeError(f"{name} must be a string, got {type(param).__name__}")
    if not param:
        raise ValueError(f"{name} must be a non-empty string")
    return param

def _is_subpath(child: Path, parent: Path) -> bool:
    try:
        child_resolved = child.resolve()
        parent_resolved = parent.resolve()
    except Exception:
        return False
    return parent_resolved in child_resolved.parents or child_resolved == parent_resolved


# ------------------------------
# 核心加载函数 (修改为生成器模式)
# ------------------------------

DEFAULT_PATTERNS: Tuple[str, ...] = (
    "processed_solutions_batch_*.json",
    "wenjiajia_batch_*.json",
)

def _load_json_records(path: Path, strict: bool = False) -> List[Dict[str, Any]]:
    """从单个JSON文件加载记录"""
    records = []
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        if strict:
            raise
        return records

    def add_item(item: Any) -> None:
        if isinstance(item, dict):
            records.append(item)
        elif strict:
            raise TypeError(f"Non-dict item in {path}: {type(item).__name__}")

    if isinstance(data, list):
        for item in data:
            add_item(item)
    elif isinstance(data, dict):
        # 检查常见容器键
        for key in ("data", "items", "problems", "entries", "list"):
            if isinstance(data.get(key), list):
                for item in data[key]:
                    add_item(item)
                break
        else:
            add_item(data)
    elif strict:
        raise TypeError(f"Unsupported JSON root in {path}: {type(data).__name__}")

    return records

def json_files_generator(directory: str, patterns: Optional[Sequence[str]] = None, 
                        workspace_root: Optional[str] = None, strict: bool = False):
    """生成器函数，用于流式加载JSON记录"""
    dir_path = Path(directory)
    
    if workspace_root:
        root = Path(workspace_root)
        if not _is_subpath(dir_path, root):
            raise PermissionError(f"Directory '{dir_path}' is outside workspace root '{root}'")

    patterns = patterns or DEFAULT_PATTERNS
    files = set()
    for pat in patterns:
        files.update(dir_path.glob(pat))
    
    # 自然排序
    sorted_files = sorted(files, key=lambda p: _natural_key(p.name))
    
    for file_path in sorted_files:
        for record in _load_json_records(file_path, strict):
            yield record


# ------------------------------
# Dataset 封装类 (修改为HF Datasets兼容)
# ------------------------------

class HFDataset:
    def __init__(self, dataset: Dataset):
        self._dataset = dataset
    
    def __iter__(self):
        return iter(self._dataset)
    
    def __len__(self) -> int:
        return len(self._dataset)
    
    def find_first(self, key: str, value: Any) -> Optional[Dict[str, Any]]:
        _ensure_str(key, "key")
        for rec in self._dataset:
            if isinstance(rec, dict) and rec.get(key) == value:
                return rec
        return None
    
    def find_all(self, key: str, value: Any) -> List[Dict[str, Any]]:
        _ensure_str(key, "key")
        return [rec for rec in self._dataset if isinstance(rec, dict) and rec.get(key) == value]
    
    def search_text(self, keys: Sequence[str], query: str, case_sensitive: bool = False) -> List[Dict[str, Any]]:
        if not isinstance(keys, (list, tuple)) or not keys:
            raise TypeError("keys must be a non-empty sequence of field names")
        q = _ensure_str(query, "query")
        if not case_sensitive:
            q = q.lower()
        
        results = []
        for rec in self._dataset:
            if not isinstance(rec, dict):
                continue
            for k in keys:
                v = rec.get(k)
                if isinstance(v, str):
                    hay = v if case_sensitive else v.lower()
                    if q in hay:
                        results.append(rec)
                        break
        return results
    
    @classmethod
    def from_directory(
        cls,
        directory: str,
        patterns: Optional[Sequence[str]] = None,
        workspace_root: Optional[str] = None,
        strict: bool = False,
        streaming: bool = False,
    ) -> "HFDataset":
        """创建HF Dataset实例
        
        Args:
            streaming: 如果为True，使用流式模式处理大数据集
        """
        # 创建数据集
        ds = Dataset.from_generator(
            json_files_generator,
            gen_kwargs={
                "directory": directory,
                "patterns": patterns,
                "workspace_root": workspace_root,
                "strict": strict
            },
            streaming=streaming
        )
        return cls(ds)
    
    def save_to_disk(self, path: str):
        """保存数据集到磁盘"""
        self._dataset.save_to_disk(path)
    
    @classmethod
    def load_from_disk(cls, path: str) -> "HFDataset":
        """从磁盘加载数据集"""
        return cls(Dataset.load_from_disk(path))
    
    def prepare_for_training(self, tokenizer, max_length=128):
        """预处理数据用于训练（如分词）"""
        def tokenize_function(examples):
            return tokenizer(examples["text"], padding="max_length", truncation=True, max_length=max_length)
        
        self._dataset = self._dataset.map(tokenize_function, batched=True)
        return self
    
    def get_hf_dataset(self) -> Dataset:
        """获取原始HF Dataset对象（供Trainer直接使用）"""
        return self._dataset
    
    def push_to_hub(self, repo_id: str, **kwargs):
        """上传数据集到Hugging Face Hub"""
        self._dataset.push_to_hub(repo_id, **kwargs)


# ------------------------------
# 测试代码
# ------------------------------

if __name__ == "__main__":
    # 示例用法
    workspace = "./"
    data_dir = str(Path(workspace) / "std_dataset")

    # 创建数据集 (流式模式)
    ds = HFDataset.from_directory(
        directory=data_dir,
        workspace_root=workspace,
        strict=False,
        streaming=True  # 适合大数据集
    )

    print(f"Dataset created (streaming mode)")
    
    # 测试查询功能
    sample = ds.find_first("id", "123")
    print(f"Found sample by ID: {sample}")
    
    # 测试文本搜索
    results = ds.search_text(["title", "problem_name"], "math")
    print(f"Found {len(results)} matching records")
    
    # 保存数据集 (如果是小数据集)
    if not isinstance(ds._dataset, Dataset):  # 非流式模式
        save_path = "my_dataset"
        ds.save_to_disk(save_path)
        print(f"Dataset saved to {save_path}")
