# -*- coding: utf-8 -*-
"""成员A · 数据流水线：下载 COCO → 清洗 captions → 抽样图片 → 生成提示词。

运行：在终端执行  python pipeline.py
依赖：pip install requests pillow
"""
import json
import random
import re
import zipfile
from collections import defaultdict
from pathlib import Path

import requests
from PIL import Image

# ---------- 配置 ----------
HERE = Path(__file__).parent
DATA = HERE / "data"
RAW = DATA / "raw"
IMAGES = DATA / "images"

ANN_URL = "https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMG_URL = "https://s3.amazonaws.com/images.cocodataset.org/val2017/{}"
HEADERS = {"User-Agent": "Mozilla/5.0"}      # 不加这个会被服务器拒绝
SAMPLE_N = 100       # 抽样图片数量，想多抽就改大
SEED = 42            # 固定随机种子，保证每次抽到同一批

DATA.mkdir(exist_ok=True)
RAW.mkdir(exist_ok=True)
IMAGES.mkdir(exist_ok=True)


def step1_download():
    """下载 COCO val2017 标注（约 241MB），解压出 captions_val2017.json。"""
    zip_path = RAW / "annotations_trainval2017.zip"
    if not zip_path.exists():
        print("[1/4] 下载标注压缩包（约 241MB，请耐心）...")
        for attempt in range(1, 6):
            try:
                with requests.get(ANN_URL, stream=True, timeout=60, headers=HEADERS) as r:
                    r.raise_for_status()
                    with open(zip_path, "wb") as f:
                        for chunk in r.iter_content(1 << 20):
                            f.write(chunk)
                break
            except Exception as e:
                print(f"  重试 {attempt}/5: {e}")
                if zip_path.exists():
                    zip_path.unlink()
    else:
        print("[1/4] 标注已存在，跳过下载")

    cap_path = RAW / "captions_val2017.json"
    if not cap_path.exists():
        print("  解压 captions_val2017.json ...")
        with zipfile.ZipFile(zip_path) as z:
            z.extract("annotations/captions_val2017.json", RAW)
        (RAW / "annotations" / "captions_val2017.json").rename(cap_path)
    return json.load(open(cap_path, encoding="utf-8"))


def step2_clean(coco):
    """清洗标注：转小写、去重、过滤长度，输出 data/captions.json。"""
    print("[2/4] 清洗 captions ...")
    by_img = defaultdict(list)
    for ann in coco["annotations"]:
        by_img[ann["image_id"]].append(ann["caption"])

    result = []
    for img in coco["images"]:
        caps = []
        for raw in by_img[img["id"]]:
            text = re.sub(r"\s+", " ", raw.lower().strip())
            text = re.sub(r"[^a-z0-9 ,.']", "", text)
            if 2 <= len(text.split()) <= 40 and text not in caps:
                caps.append(text)
        if caps:
            result.append({
                "image_id": img["id"],
                "file_name": img["file_name"],
                "captions": caps,
            })
    json.dump(result, open(DATA / "captions.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"  清洗完成：{len(result)} 张有效图片 -> data/captions.json")
    return result


def step3_sample(samples):
    """按固定种子抽样并下载图片，输出 data/images/ 和 sampled.json。"""
    print(f"[3/4] 抽样 {SAMPLE_N} 张并下载图片 ...")
    random.seed(SEED)
    picked = random.sample(samples, min(SAMPLE_N, len(samples)))
    ok = []
    for item in picked:
        path = IMAGES / item["file_name"]
        if not path.exists():
            try:
                r = requests.get(IMG_URL.format(item["file_name"]),
                                 timeout=30, headers=HEADERS)
                r.raise_for_status()
                path.write_bytes(r.content)
                Image.open(path).verify()
            except Exception as e:
                print(f"  跳过 {item['file_name']}: {e}")
                continue
        ok.append(item)
    json.dump(ok, open(IMAGES / "sampled.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"  下载完成：{len(ok)} 张 -> data/images/")
    return ok


def step4_prompts(sampled):
    """生成提示词 data/prompts.json 和抽样报告 sample_report.md。"""
    print("[4/4] 生成提示词和抽样报告 ...")
    suffix = ", photorealistic, high resolution, detailed, natural lighting"
    negative = "low quality, blurry, watermark, text, deformed, bad anatomy"
    prompts = []
    for item in sampled:
        ref = item["captions"][0]
        prompts.append({
            "image_id": item["image_id"],
            "file_name": item["file_name"],
            "prompt": ref.rstrip(".") + suffix,
            "negative_prompt": negative,
            "reference_caption": ref,
        })
    json.dump(prompts, open(DATA / "prompts.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    lines = ["# 抽样报告（成员A·数据流水线）", "",
             f"- 抽样数量：**{len(sampled)} 张**",
             f"- 随机种子：{SEED}（可复现）",
             "- 数据来源：COCO val2017", "",
             "## 交付物", "",
             "| 文件 | 说明 |", "| --- | --- |",
             "| data/images/*.jpg | 抽样图片 |",
             "| data/captions.json | 清洗后的人工描述 |",
             "| data/prompts.json | 生成提示词+负向提示词 |", ""]
    for item in sampled[:5]:
        lines.append(f"- `{item['file_name']}`：{item['captions'][0]}")
    (HERE / "sample_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"  提示词 {len(prompts)} 条 -> data/prompts.json")
    print("  报告 -> sample_report.md")


def main():
    print("=" * 50)
    coco = step1_download()
    samples = step2_clean(coco)
    sampled = step3_sample(samples)
    step4_prompts(sampled)
    print("=" * 50)
    print("全部完成！交付物：data/images/、data/captions.json、data/prompts.json、sample_report.md")


if __name__ == "__main__":
    main()
