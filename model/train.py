"""统一训练脚本（成员 C）：支持 baseline / attention / transformer 三种架构。

输入契约（由 A、B 产出，桩数据可先用 stub_data.py 生成）：
- --manifest  数据清单 JSON：[{image_id, image_path, captions[]}]
- --features  features.h5：key=image_id, value=固定维度向量
- --vocab     vocab.json：含 <pad> <start> <end> <unk>

用法示例：
    python3 train.py --arch baseline    --epochs 5 --out-dir ckpt_baseline
    python3 train.py --arch attention   --epochs 5 --out-dir ckpt_attention
    python3 train.py --arch transformer --epochs 5 --out-dir ckpt_transformer
"""

import argparse
import csv
import json
import os

import h5py
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from vocab import Vocabulary
from baseline import BaselineModel
from attention import AttentionDecoder
from transformer_decoder import TransformerCaptioner


class CaptionDataset(Dataset):
    """读取数据清单 + 特征缓存；训练时随机抽一条参考描述。"""

    def __init__(self, manifest_path: str, features_path: str,
                 vocab: Vocabulary, h5, max_len: int = 30):
        with open(manifest_path, "r", encoding="utf-8") as f:
            self.items = json.load(f)
        self.vocab = vocab
        self.h5 = h5
        self.max_len = max_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        item = self.items[idx]
        feat = torch.from_numpy(self.h5[str(item["image_id"])][()]).float()
        caption = self.items[idx]["captions"][np.random.randint(len(item["captions"]))]
        ids = self.vocab.encode(caption)[: self.max_len - 1]
        seq = [self.vocab.start_id] + ids + [self.vocab.end_id]
        return feat, torch.tensor(seq, dtype=torch.long)


def collate(batch, pad_id):
    feats, seqs = zip(*batch)
    feats = torch.stack(feats)
    L = max(s.size(0) for s in seqs)
    padded = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    for i, s in enumerate(seqs):
        padded[i, : s.size(0)] = s
    return feats, padded


def build_model(arch: str, vocab_size: int, feat_dim: int, pad_id: int):
    if arch == "baseline":
        return BaselineModel(vocab_size, feat_dim=feat_dim, pad_id=pad_id)
    if arch == "attention":
        return AttentionDecoder(vocab_size, feat_dim=feat_dim, pad_id=pad_id)
    if arch == "transformer":
        return TransformerCaptioner(vocab_size, feat_dim=feat_dim, pad_id=pad_id)
    raise ValueError(f"未知架构: {arch}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["baseline", "attention", "transformer"], required=True)
    ap.add_argument("--manifest", default="stub_data/manifest.json")
    ap.add_argument("--features", default="stub_data/features.h5")
    ap.add_argument("--vocab", default="stub_data/vocab.json")
    ap.add_argument("--out-dir", default="ckpt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--feat-dim", type=int, default=2048)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Vocabulary.load(args.vocab)
    h5 = h5py.File(args.features, "r")
    dataset = CaptionDataset(args.manifest, args.features, vocab, h5)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=args.num_workers,
                        collate_fn=lambda b: collate(b, vocab.pad_id))

    model = build_model(args.arch, len(vocab), args.feat_dim, vocab.pad_id).to(device)
    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    print(f"[{args.arch}] 参数量: {sum(p.numel() for p in model.parameters()):,}  设备: {device}")
    log_path = os.path.join(args.out_dir, "train_log.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(["epoch", "loss", "ppl"])

    model.train()
    for epoch in range(1, args.epochs + 1):
        total, n_tokens = 0.0, 0
        for feats, seq in loader:
            feats, seq = feats.to(device), seq.to(device)
            logits = model(feats, seq[:, :-1])
            loss = criterion(logits.reshape(-1, logits.size(-1)), seq[:, 1:].reshape(-1))
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            n = (seq[:, 1:] != vocab.pad_id).sum().item()
            total += loss.item() * n
            n_tokens += n
        avg_loss = total / max(n_tokens, 1)
        with open(log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow([epoch, f"{avg_loss:.4f}", f"{np.exp(avg_loss):.2f}"])
        print(f"epoch {epoch:3d}/{args.epochs}  loss={avg_loss:.4f}  ppl={np.exp(avg_loss):.2f}")
        torch.save({"arch": args.arch, "model_state": model.state_dict(),
                    "vocab_size": len(vocab), "feat_dim": args.feat_dim,
                    "pad_id": vocab.pad_id},
                   os.path.join(args.out_dir, "model.pt"))

    h5.close()
    print(f"训练完成 → checkpoint: {os.path.join(args.out_dir, 'model.pt')}  日志: {log_path}")


if __name__ == "__main__":
    main()
