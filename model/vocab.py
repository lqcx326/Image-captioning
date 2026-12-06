"""词表加载工具（C 模块使用方）。

接口契约（第1周定死）：
- vocab.json 由成员 A 产出，需包含特殊 token：`<pad> <start> <end> <unk>`。
- 本文件只负责"读取"，词表的构建归 A 负责。

兼容三种常见格式：
1. {"itos": ["<pad>", "<start>", ...], "stoi": {...}}（推荐）
2. {"word2idx": {...}, "idx2word": [...]}（别名兼容）
3. {"<pad>": 0, "<start>": 1, "word": 4, ...}（成员 A 的 build_vocab.py 产出格式）
"""

import json
import re
from typing import Dict, List

PAD, START, END, UNK = "<pad>", "<start>", "<end>", "<unk>"
SPECIAL_TOKENS = [PAD, START, END, UNK]


class Vocabulary:
    def __init__(self, itos: List[str], stoi: Dict[str, int]):
        for t in SPECIAL_TOKENS:
            assert t in stoi, f"词表缺少特殊 token: {t}"
        assert len(itos) == len(stoi), "itos 与 stoi 大小不一致"
        self.itos = itos
        self.stoi = stoi

    @classmethod
    def load(cls, path: str) -> "Vocabulary":
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if "itos" in obj and "stoi" in obj:
            return cls(obj["itos"], obj["stoi"])
        if "word2idx" in obj and "idx2word" in obj:
            return cls(obj["idx2word"], obj["word2idx"])
        # 成员 A 的扁平格式：{"<pad>": 0, ..., "dog": 12, ...} → 反推 itos
        if PAD in obj and isinstance(obj[PAD], int):
            stoi = obj
            itos = [""] * len(stoi)
            for word, idx in stoi.items():
                itos[idx] = word
            return cls(itos, stoi)
        raise ValueError(f"无法识别的词表格式: {list(obj.keys())}")

    # ---- 编解码 ----
    def encode(self, caption: str) -> List[int]:
        # 与成员 A 的 caption_dataset.tokenize 保持一致，避免标点导致词表对不上
        tokens = re.findall(r"[a-z]+", caption.lower())
        unk = self.stoi[UNK]
        return [self.stoi.get(t, unk) for t in tokens]

    def decode(self, ids: List[int], stop_at_end: bool = True) -> str:
        words = []
        for i in ids:
            t = self.itos[i] if 0 <= i < len(self.itos) else UNK
            if t in SPECIAL_TOKENS:
                if t == END and stop_at_end:
                    break
                if t in (PAD, START):
                    continue
            words.append(t)
        return " ".join(words)

    def __len__(self):
        return len(self.itos)

    @property
    def pad_id(self):
        return self.stoi[PAD]

    @property
    def start_id(self):
        return self.stoi[START]

    @property
    def end_id(self):
        return self.stoi[END]

    @property
    def unk_id(self):
        return self.stoi[UNK]
