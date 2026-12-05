# -*- coding: utf-8 -*-
"""成员A · 数据流水线（轻量版）：无需下载 241MB 标注。

运行：py pipeline.py
依赖：py -m pip install requests pillow
"""
import json
import random
import re
from collections import defaultdict
from pathlib import Path

import requests
from PIL import Image

HERE = Path(__file__).parent
DATA = HERE / "data" if (HERE / "data").exists() else HERE
IMAGES = DATA / "images"
IMAGES.mkdir(exist_ok=True)

IMG_URL = "https://s3.amazonaws.com/images.cocodataset.org/val2017/{}"
HEADERS = {"User-Agent": "Mozilla/5.0"}
SAMPLE_N = 20       # 抽样数量，轻量版默认 20 张（下载快）
SEED = 42


def find_captions():
    """在几个常见位置找 captions_val2017.json。"""
    for p in [HERE / "captions_val2017.json",
              HERE / "data" / "captions_val2017.json",
              HERE / "data" / "raw" / "captions_val2017.json",
              DATA / "captions_val2017.json"]:
        if p.exists():
            print(f"[1/4] 使用本地标注：{p.name}（{p.stat().st_size // 1024} KB）")
            return json.load(open(p, encoding="utf-8"))
    raise FileNotFoundError("找不到 captions_val2017.json，请把它放在本脚本同一文件夹")


def step2_clean(coco):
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
            result.append({"image_id": img["id"], "file_name": img["file_name"], "captions": caps})
    json.dump(result, open(DATA / "captions.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(f"  清洗完成：{len(result)} 张有效图片 -> data/captions.json")
    return result


def step3_sample(samples):
    print(f"[3/4] 抽样 {SAMPLE_N} 张并下载图片（约几十秒）...")
    random.seed(SEED)
    picked = random.sample(samples, min(SAMPLE_N, len(samples)))
    ok = []
    for item in picked:
        path = IMAGES / item["file_name"]
        if not path.exists():
            try:
                r = requests.get(IMG_URL.format(item["file_name"]), timeout=30, headers=HEADERS)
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
    print("[4/4] 生成提示词和抽样报告 ...")
    suffix = ", photorealistic, high resolution, detailed, natural lighting"
    negative = "low quality, blurry, watermark, text, deformed, bad anatomy"
    prompts = []
    for item in sampled:
        ref = item["captions"][0]
        prompts.append({"image_id": item["image_id"], "file_name": item["file_name"],
                        "prompt": ref.rstrip(".") + suffix,
                        "negative_prompt": negative, "reference_caption": ref})
    json.dump(prompts, open(DATA / "prompts.json", "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    lines = ["# 抽样报告（成员A·数据流水线）", "",
             f"- 抽样数量：**{len(sampled)} 张**", f"- 随机种子：{SEED}（可复现）",
             "- 数据来源：COCO val2017（轻量标注）", "", "## 交付物", "",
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
    coco = find_captions()
    samples = step2_clean(coco)
    sampled = step3_sample(samples)
    step4_prompts(sampled)
    print("=" * 50)
    print("全部完成！交付物：data/images/、data/captions.json、data/prompts.json、sample_report.md")


if __name__ == "__main__":
    main()
