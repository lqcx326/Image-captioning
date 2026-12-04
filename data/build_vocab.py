import json
import re
from collections import Counter
from pathlib import Path

DATA_DIR = Path(__file__).parent

counter = Counter()
with open(DATA_DIR / "train.json", encoding="utf-8") as f:
    data = json.load(f)

for item in data:
    for cap in item["captions"]:
        words = re.findall(r"[a-z]+", cap.lower())
        counter.update(words)

# 固定特殊 token
vocab = {
    "<pad>": 0,
    "<start>": 1,
    "<end>": 2,
    "<unk>": 3
}
# 只加入出现不少于2次的单词，减少词表大小
for word, freq in counter.items():
    if freq >= 2:
        vocab[word] = len(vocab)

with open(DATA_DIR / "vocab.json", "w", encoding="utf-8") as f:
    json.dump(vocab, f, ensure_ascii=False, indent=2)

print(f"词表总大小：{len(vocab)}")
