import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

names = {}
for split in ["train", "val", "test"]:
    with open(f"data/{split}.json", encoding="utf-8") as f:
        for item in json.load(f):
            names[item["image_id"]] = item["image_path"]

out_dir = "data/coco_imgs"
os.makedirs(out_dir, exist_ok=True)

def download(item):
    image_id, name = item
    path = os.path.join(out_dir, name)
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return
    url = f"http://images.cocodataset.org/train2017/{name}"
    urllib.request.urlretrieve(url, path)
    print("downloaded", name)

with ThreadPoolExecutor(max_workers=8) as pool:
    list(pool.map(download, names.items()))

print(f"完成，共 {len(names)} 张")
