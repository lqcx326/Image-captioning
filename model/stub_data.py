"""桩数据生成（成员 C 独立开发用，遵循分工方案"桩数据并行"原则）。

生成与 A/B 接口契约完全一致的假数据，用于在拿到真实数据前跑通 C 的全部模块：
- stub_data/manifest.json        数据清单 [{image_id, image_path, captions[]}]（A 的契约）
- stub_data/vocab.json           词表（A 的契约，含 <pad> <start> <end> <unk>）
- stub_data/features.h5          特征文件 key=image_id, value=固定维度向量（B 的契约）

用法：python3 stub_data.py [--num-images 200] [--out-dir stub_data]
注意：真实数据到位后此目录整体删除即可，不影响正式代码。
"""

import argparse
import json
import os
import random

import h5py
import numpy as np

from vocab import SPECIAL_TOKENS

TEMPLATES = [
    "a dog is running on the grass",
    "a man riding a bicycle down the street",
    "a cat sits on a couch in the living room",
    "two children playing with a ball in the park",
    "a woman holding an umbrella in the rain",
    "a bird flying over the ocean at sunset",
    "a group of people eating dinner at a table",
    "a car parked next to a tall building",
    "a boy reading a book under a tree",
    "a person walking a dog along the beach",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-images", type=int, default=200)
    ap.add_argument("--feat-dim", type=int, default=2048)
    ap.add_argument("--out-dir", type=str, default="stub_data")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    rng = np.random.default_rng(42)

    # 1. 词表（正式版由 A 产出；这里只为桩数据自洽）
    words = sorted({w for cap in TEMPLATES for w in cap.split()})
    itos = SPECIAL_TOKENS + words
    stoi = {w: i for i, w in enumerate(itos)}
    with open(os.path.join(args.out_dir, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump({"itos": itos, "stoi": stoi}, f, ensure_ascii=False, indent=2)

    # 2. 数据清单
    manifest = []
    for i in range(args.num_images):
        caps = rng.choice(TEMPLATES, size=2, replace=False).tolist()
        manifest.append({
            "image_id": f"img_{i:05d}",
            "image_path": f"images/img_{i:05d}.jpg",   # 桩数据无真实图片
            "captions": caps,
        })
    with open(os.path.join(args.out_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # 3. 特征文件（key=image_id, value=固定维度向量）
    with h5py.File(os.path.join(args.out_dir, "features.h5"), "w") as h5:
        for m in manifest:
            h5.create_dataset(m["image_id"], data=rng.normal(0, 1, args.feat_dim).astype(np.float32))

    print(f"桩数据已生成 → {args.out_dir}/  (vocab={len(itos)}, images={args.num_images}, feat_dim={args.feat_dim})")


if __name__ == "__main__":
    main()
