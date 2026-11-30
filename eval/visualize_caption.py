"""
============================================
【功能】
读取真值、预测JSON，生成图片+参考caption+生成caption对照图，用于报告样例展示、bad case分析。

【调用】
python visualize_caption.py --ref 真值.json --pred 预测.json --img_root 图片目录
参数：
--bad_case 预留低分坏样本筛选（后续对接评测分数）

【依赖约定】
需要A提供 image2path.json：image_id -> 图片文件名映射
输出图片默认保存到 vis_result/

【状态】
✅ 接口对齐评测脚本
❌ 自动按CIDEr挑坏样本：待后续对接分数
============================================
"""


import json
import argparse
import matplotlib.pyplot as plt
from PIL import Image
import os

plt.rcParams['font.sans-serif'] = ['Arial']  # 英文图，避免中文乱码
plt.rcParams['axes.unicode_minus'] = False

def load_json(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

def visualize_samples(ref_path, pred_path, img_root, save_dir="vis_result", top_n=6, bad_case=False):
    """
    ref_path: 真值json
    pred_path: 预测json
    img_root: 图片文件夹根目录，比如 "../data/coco_imgs/"
    save_dir: 生成的图保存位置
    top_n: 画多少张
    bad_case=True 时，按CIDEr分数从低到高排序（坏样本）
    """
    os.makedirs(save_dir, exist_ok=True)
    ref_data = load_json(ref_path)
    pred_data = load_json(pred_path)

    # 转字典
    ref_dict = {item["image_id"]: item["captions"] for item in ref_data}
    pred_dict = {item["image_id"]: item["generated_caption"] for item in pred_data}

    # 【这里注意】真实项目里，A要额外给一个 image_id -> 图片文件名 的映射
    # 你后面让A提供 image2path.json，格式：{"101": "000000101.jpg"}
    image2path_path = os.path.join(img_root, "image2path.json")
    if os.path.exists(image2path_path):
        with open(image2path_path, "r", encoding="utf-8") as f:
            id2name = json.load(f)
    else:
        print("⚠️ 警告：找不到 image2path.json，暂时用占位文件名，等A补充！")
        id2name = {str(k): f"{k}.jpg" for k in ref_dict.keys()}

    imgid_list = list(ref_dict.keys())
    if bad_case:
        # 后面可以接入评测分数，这里先预留，等有分数再排序
        print("⚠️ Bad case排序暂未接入分数，等评测结果对接后启用")

    imgid_list = imgid_list[:top_n]

    for idx, imgid in enumerate(imgid_list):
        img_name = id2name.get(str(imgid), f"{imgid}.jpg")
        img_path = os.path.join(img_root, img_name)

        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"跳过图片 {img_path}, 读取失败: {e}")
            continue

        ref_caps = "\n".join([f"- {s}" for s in ref_dict[imgid]])
        pred_cap = pred_dict[imgid]

        fig, ax = plt.subplots(1, 1, figsize=(8, 6))
        ax.imshow(img)
        ax.axis("off")
        text = f"Image ID: {imgid}\n\n【Reference】\n{ref_caps}\n\n【Generated】\n{pred_cap}"
        plt.figtext(0.02, 0.02, text, fontsize=10, va="bottom")
        plt.tight_layout()
        out_file = os.path.join(save_dir, f"vis_{imgid}.png")
        plt.savefig(out_file, dpi=200, bbox_inches="tight")
        plt.close()
        print(f"保存：{out_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="图像描述可视化，生成对照图")
    parser.add_argument("--ref", type=str, required=True, help="真值json")
    parser.add_argument("--pred", type=str, required=True, help="预测json")
    parser.add_argument("--img_root", type=str, required=True, help="图片存放文件夹")
    parser.add_argument("--save_dir", type=str, default="vis_result")
    parser.add_argument("--num", type=int, default=6, help="可视化样本数量")
    parser.add_argument("--bad_case", action="store_true", help="开启bad case筛选（后续对接分数）")
    args = parser.parse_args()
    visualize_samples(args.ref, args.pred, args.img_root, args.save_dir, args.num, args.bad_case)
