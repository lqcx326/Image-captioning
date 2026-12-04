import json
import re
from pathlib import Path
from torch.utils.data import Dataset
from PIL import Image

DATA_DIR = Path(__file__).parent

def tokenize(text):
    return re.findall(r"[a-z]+", text.lower())


class CaptionDataset(Dataset):
    def __init__(self, split="train", transform=None, max_len=20):
        with open(DATA_DIR / f"{split}.json", encoding="utf-8") as f:
            self.data = json.load(f)
        with open(DATA_DIR / "vocab.json", encoding="utf-8") as f:
            self.vocab = json.load(f)
        self.transform = transform
        self.max_len = max_len

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img = Image.open(DATA_DIR / item["image_path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)

        cap = item["captions"][0]
        words = tokenize(cap)
        ids = [self.vocab["<start>"]]
        for w in words:
            ids.append(self.vocab.get(w, self.vocab["<unk>"]))
        ids.append(self.vocab["<end>"])

        if len(ids) < self.max_len:
            ids += [self.vocab["<pad>"]] * (self.max_len - len(ids))
        else:
            ids = ids[:self.max_len]
            ids[-1] = self.vocab["<end>"]

        return {
            "image_id": item["image_id"],
            "image": img,
            "caption_ids": ids
        }


# 自测代码
if __name__ == "__main__":
    ds = CaptionDataset("train")
    sample = ds[0]
    print("caption_ids：", sample["caption_ids"])
