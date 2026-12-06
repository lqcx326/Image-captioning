"""成员 B：图像特征提取，生成 C 可直接读取的 features.h5。

契约：
- 输入：A 的数据清单 [{image_id, image_path, captions[]}]
- 输出：features.h5，dataset name = str(image_id)，value = float32 向量 (feat_dim,)
- 默认 feat_dim=2048，对应 ResNet-50/101/152 去掉 fc 后的全局平均池化输出

常用命令：
    # 真实数据（图片放在 data/ 下，image_path 是相对 data/ 的文件名）
    python features/extract_features.py \
        --manifest data/train.json data/val.json data/test.json \
        --img_root data --backbone resnet50 \
        --out features/features_resnet50.h5

    # 没有图片时的流水线自测（随机张量，不读磁盘图片）
    python features/extract_features.py --synthetic 20 \
        --out features/features_smoke.h5

    # 只校验 h5 是否覆盖清单，不做任何修改
    python features/extract_features.py --validate-only \
        --manifest data/train.json data/val.json data/test.json \
        --out features/features_resnet50.h5
"""

import argparse
import csv
import json
import os
import time
from pathlib import Path

import numpy as np


BACKBONES = ("resnet50", "resnet101", "resnet152")
DEFAULT_MANIFESTS = ("data/train.json", "data/val.json", "data/test.json")


def h5_key(image_id):
    """全队统一的 h5 key 形式：字符串化的 image_id。"""
    return str(image_id)


def parse_args():
    p = argparse.ArgumentParser(description="成员 B：ResNet 图像特征提取 → features.h5")
    p.add_argument("--manifest", nargs="*", default=None,
                   help="A 的数据清单 JSON，可传多个；默认自动使用 train/val/test.json")
    p.add_argument("--img_root", default="data",
                   help="图片根目录；image_path 会拼到该目录下")
    p.add_argument("--backbone", choices=BACKBONES, default="resnet50")
    p.add_argument("--out", default="features/features_resnet50.h5", help="输出 h5 路径")
    p.add_argument("--report", default="features/backbone_report.csv",
                   help="骨干网络速度记录 CSV")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    p.add_argument("--feat-dim", type=int, default=2048)
    p.add_argument("--synthetic", type=int, default=0,
                   help=">0 时用随机张量自测 N 张，不读取真实图片")
    p.add_argument("--no-pretrained", action="store_true",
                   help="不加载 ImageNet 预训练权重（仅用于无网络时自测）")
    p.add_argument("--max-images", type=int, default=0, help=">0 时只处理前 N 张，便于快速试跑")
    p.add_argument("--validate-only", action="store_true",
                   help="只校验已有 h5 与清单是否匹配，不写文件")
    return p.parse_args()


def manifest_paths(args):
    if args.manifest:
        return args.manifest
    existing = [p for p in DEFAULT_MANIFESTS if Path(p).exists()]
    if not existing:
        raise FileNotFoundError(
            "找不到默认清单 data/train.json / val.json / test.json，请用 --manifest 显式指定"
        )
    return existing


def load_items(args):
    """读取清单并去重；合成模式下可完全没有清单文件。"""
    if args.synthetic and not args.manifest:
        items = [
            {"image_id": "synth_%05d" % i, "image_path": ""}
            for i in range(args.synthetic)
        ]
    else:
        items = []
        for path in manifest_paths(args):
            with open(path, "r", encoding="utf-8") as f:
                items.extend(json.load(f))

    if args.max_images > 0:
        items = items[: args.max_images]
    if args.synthetic > 0:
        items = items[: args.synthetic]

    seen = set()
    unique = []
    for item in items:
        key = h5_key(item["image_id"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return unique


def resolve_image_path(img_root, image_path):
    p = Path(image_path)
    return p if p.is_absolute() else Path(img_root) / p


def build_transform():
    from torchvision import transforms

    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])


def build_backbone(backbone, pretrained, device):
    import torch
    import torch.nn as nn
    from torchvision import models

    try:
        weights_map = {
            "resnet50": models.ResNet50_Weights.IMAGENET1K_V1,
            "resnet101": models.ResNet101_Weights.IMAGENET1K_V1,
            "resnet152": models.ResNet152_Weights.IMAGENET1K_V1,
        }
        weights = weights_map[backbone] if pretrained else None
        model = getattr(models, backbone)(weights=weights)
    except (AttributeError, TypeError):
        # 兼容旧版 torchvision
        model = getattr(models, backbone)(pretrained=pretrained)

    model.fc = nn.Identity()
    model.to(device).eval()
    return model


def append_report(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def extract(args, items):
    import h5py
    import torch
    from PIL import Image

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("指定了 --device cuda，但当前环境没有可用 GPU")
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cuda" if args.device == "cuda" else "cpu")
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model = build_backbone(args.backbone, not args.no_pretrained, device)
    transform = None if args.synthetic else build_transform()

    written = 0
    skipped = 0
    failed = []
    start = time.time()

    mode = "a" if out_path.exists() else "w"
    with h5py.File(out_path, mode) as h5:
        h5.attrs["backbone"] = args.backbone
        h5.attrs["feat_dim"] = args.feat_dim
        h5.attrs["pretrained"] = not args.no_pretrained
        h5.attrs["key_format"] = "str(image_id)"

        for begin in range(0, len(items), args.batch_size):
            batch = items[begin: begin + args.batch_size]
            tensors = []
            keys = []
            for item in batch:
                key = h5_key(item["image_id"])
                if key in h5:
                    skipped += 1
                    continue
                try:
                    if args.synthetic:
                        img = torch.randn(3, 224, 224)
                    else:
                        img_path = resolve_image_path(args.img_root, item["image_path"])
                        img = transform(Image.open(img_path).convert("RGB"))
                except Exception as exc:
                    failed.append({"image_id": item["image_id"], "error": str(exc)})
                    continue
                tensors.append(img)
                keys.append(key)

            if not tensors:
                continue

            x = torch.stack(tensors).to(device)
            with torch.no_grad():
                vectors = model(x).cpu().numpy().astype(np.float32)

            if vectors.shape[1] != args.feat_dim:
                raise ValueError(
                    "特征维度不匹配：模型输出 %d，声明 --feat-dim=%d"
                    % (vectors.shape[1], args.feat_dim)
                )

            for key, vec in zip(keys, vectors):
                h5.create_dataset(key, data=vec)
            written += len(keys)
            print("[%d/%d] 已写入 %d 条，跳过已存在 %d 条"
                  % (min(begin + args.batch_size, len(items)), len(items), written, skipped))

        h5.attrs["image_count"] = len(h5)
        h5.attrs["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")

    elapsed = time.time() - start
    append_report(args.report, {
        "backbone": args.backbone,
        "pretrained": not args.no_pretrained,
        "device": str(device),
        "images": written,
        "elapsed_sec": round(elapsed, 2),
        "images_per_sec": round(written / max(elapsed, 1e-6), 2),
        "out": str(out_path),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    })

    print("完成：新写入 %d 条，跳过已存在 %d 条，失败 %d 条，耗时 %.2fs → %s"
          % (written, skipped, len(failed), elapsed, out_path))
    if failed:
        print("失败样例（前 5 条）：")
        for row in failed[:5]:
            print(" ", row)
    return 0 if not failed else 1


def validate(args, items):
    import h5py

    expected = {h5_key(item["image_id"]) for item in items}
    with h5py.File(args.out, "r") as h5:
        actual = set(h5.keys())
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        bad = []
        for key in sorted(expected & actual):
            ds = h5[key]
            if ds.shape != (args.feat_dim,) or ds.dtype != np.float32:
                bad.append((key, ds.shape, str(ds.dtype)))

    print("校验 %s" % args.out)
    print("  清单图片数：%d，h5 图片数：%d" % (len(expected), len(actual)))
    print("  缺失：%d，多余：%d，形状/dtype 异常：%d"
          % (len(missing), len(extra), len(bad)))
    if missing:
        print("  缺失样例：", missing[:5])
    if extra:
        print("  多余样例：", extra[:5])
    if bad:
        print("  异常样例：", bad[:5])
    return 0 if not missing and not bad else 1


def main():
    args = parse_args()
    items = load_items(args)
    if not items:
        raise SystemExit("没有可处理的图片条目，请检查 --manifest / --synthetic 参数")
    if args.validate_only:
        return validate(args, items)
    return extract(args, items)


if __name__ == "__main__":
    raise SystemExit(main())
