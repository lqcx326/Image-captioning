"""推理脚本（成员 C）：加载 checkpoint 对给定图像批量生成描述。

输出契约（供 D 的评测脚本使用）：预测 JSON，每条为 {"image_id", "generated_caption"}。

解码策略：
- 默认贪心解码（本模块自带，保证可独立运行）；
- --beam K：优先尝试导入成员 B 的 beam search 实现（`beam_search.beam_search_decode`），
  未找到则回退贪心并提示。分工方案中 beam search 归 B 实现，此处只留调用钩子。

用法示例：
    python3 generate.py --ckpt ckpt_baseline/model.pt --split test --out predictions.json
"""

import argparse
import json
import os

import h5py
import torch

from vocab import Vocabulary
from baseline import BaselineModel
from attention import AttentionDecoder
from transformer_decoder import TransformerCaptioner


def load_model(ckpt_path: str, device):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    arch, vs, fd, pad = ckpt["arch"], ckpt["vocab_size"], ckpt["feat_dim"], ckpt["pad_id"]
    if arch == "baseline":
        model = BaselineModel(vs, feat_dim=fd, pad_id=pad)
    elif arch == "attention":
        model = AttentionDecoder(vs, feat_dim=fd, pad_id=pad)
    else:
        model = TransformerCaptioner(vs, feat_dim=fd, pad_id=pad)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, arch


def try_beam_search(model, feats, vocab, beam_k, max_len):
    """调用 B 的 beam search。
    优先从本目录导入；否则从团队仓库的 ../features/ 目录导入。
    未找到实现则返回 None，调用方回退贪心。
    """
    try:
        from beam_search import beam_search_decode
    except ImportError:
        import sys
        from pathlib import Path
        features_dir = Path(__file__).resolve().parent.parent / "features"
        if str(features_dir) not in sys.path:
            sys.path.insert(0, str(features_dir))
        try:
            from beam_search import beam_search_decode
        except ImportError:
            print(f"[提示] 未找到成员 B 的 beam_search.py，回退贪心解码")
            return None
    return beam_search_decode(model, feats, vocab, beam_k, max_len)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", default="stub_data/manifest.json")
    ap.add_argument("--features", default="stub_data/features.h5")
    ap.add_argument("--vocab", default="stub_data/vocab.json")
    ap.add_argument("--split", default="all", choices=["all", "head"],
                    help="all=清单全部；head=前 N 条（正式版可用 A 的划分文件替换）")
    ap.add_argument("--num", type=int, default=50, help="split=head 时的条数")
    ap.add_argument("--beam", type=int, default=0, help=">0 时尝试 B 的 beam search")
    ap.add_argument("--max-len", type=int, default=20)
    ap.add_argument("--out", default="predictions.json")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocab = Vocabulary.load(args.vocab)
    model, arch = load_model(args.ckpt, device)

    with open(args.manifest, "r", encoding="utf-8") as f:
        items = json.load(f)
    if args.split == "head":
        items = items[: args.num]

    h5 = h5py.File(args.features, "r")
    results = []
    with torch.no_grad():
        for i in range(0, len(items), 16):
            batch = items[i : i + 16]
            feats = torch.stack([
                torch.from_numpy(h5[str(m["image_id"])][()]).float() for m in batch
            ]).to(device)
            if args.beam > 0:
                seqs = try_beam_search(model, feats, vocab, args.beam, args.max_len)
            else:
                seqs = None
            if seqs is None:
                out = model.generate(feats, vocab.start_id, vocab.end_id,
                                     max_len=args.max_len)
                seqs = out[0] if isinstance(out, tuple) else out
                # 注意力模型可拿到 out[1] 的 (B, K) 权重，供 D 做注意力可视化
            for m, seq in zip(batch, seqs):
                results.append({
                    "image_id": m["image_id"],
                    "generated_caption": vocab.decode(seq.tolist()),
                })

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"[{arch}] 已生成 {len(results)} 条描述 → {args.out}")
    for r in results[:5]:
        print(f"  {r['image_id']}: {r['generated_caption']}")


if __name__ == "__main__":
    main()
