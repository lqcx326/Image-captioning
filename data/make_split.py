import json
import random
from pathlib import Path
from pycocotools.coco import COCO

# 脚本本身就在 data 文件夹里
DATA_DIR = Path(__file__).parent
ann_file = DATA_DIR / "captions_train2017.json"

coco = COCO(str(ann_file))
img_ids = coco.getImgIds()

random.seed(42)
random.shuffle(img_ids)
img_ids = img_ids[:3000]  # 取前3000张，课程实验够用

n = len(img_ids)
train_ids = img_ids[:int(n * 0.8)]
val_ids = img_ids[int(n * 0.8):int(n * 0.9)]
test_ids = img_ids[int(n * 0.9):]


def build_items(ids):
    items = []
    for img_id in ids:
        info = coco.loadImgs(img_id)[0]
        ann_ids = coco.getAnnIds(imgIds=img_id)
        anns = coco.loadAnns(ann_ids)
        captions = [a["caption"].strip() for a in anns]
        items.append({
            "image_id": img_id,
            "image_path": info["file_name"],
            "captions": captions
        })
    return items


for name, ids in [("train", train_ids), ("val", val_ids), ("test", test_ids)]:
    data = build_items(ids)
    out_path = DATA_DIR / f"{name}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"{name} 集合数量：{len(data)}")
