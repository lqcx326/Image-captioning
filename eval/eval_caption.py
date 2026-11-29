# 【功能】
# 输入真值标注JSON、模型预测JSON，输出 BLEU1~4、CIDEr 指标。
# 仅依赖 nltk，内置CIDEr实现，无需pycider。

#【调用方式（全队统一）】
#  python eval_caption.py --ref 真值.json --pred 预测.json
# 示例：
# python eval_caption.py --ref ref_sample.json --pred pred_sample.json

# 【接口约定（A、C严格遵守）】
# 1. 真值文件（--ref）
# [
#     {"image_id": 101, "captions": ["参考句1", "参考句2"]}
# ]
# 2. 预测文件（--pred，C输出）
# [
#     {"image_id": 101, "generated_caption": "模型生成句子"}
# ]
# ⚠️ generated_caption 为字符串，不是列表


# 【注意事项】
# 1. 脚本内部自动小写、空格分词
# 2. ref、pred 的 image_id 需要一一对应
# 3. 所有人统一使用本脚本评测，保证分数口径一致


# 【当前状态】
# ✅ 桩数据自测通过，接口固定；后续仅替换json即可，无需改代码
# ✅ 指标：BLEU1/2/3/4、CIDEr
# ❌ 可视化、bad case：后续迭代


import json
import math
import argparse
from collections import defaultdict
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

def load_json(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        return json.load(f)

# ========== BLEU 计算 ==========
def compute_bleu(pred_list, ref_dict):
    smooth = SmoothingFunction().method4
    bleu1_total, bleu2_total, bleu3_total, bleu4_total = 0,0,0,0
    count = 0
    for item in pred_list:
        imgid = item["image_id"]
        pred_sent = item["generated_caption"]
        pred_tokens = pred_sent.lower().split()
        refs_tokens = [s.lower().split() for s in ref_dict[imgid]]
        b1 = sentence_bleu(refs_tokens, pred_tokens, weights=(1,0,0,0), smoothing_function=smooth)
        b2 = sentence_bleu(refs_tokens, pred_tokens, weights=(0.5,0.5,0,0), smoothing_function=smooth)
        b3 = sentence_bleu(refs_tokens, pred_tokens, weights=(0.33,0.33,0.33,0), smoothing_function=smooth)
        b4 = sentence_bleu(refs_tokens, pred_tokens, weights=(0.25,0.25,0.25,0.25), smoothing_function=smooth)
        bleu1_total += b1
        bleu2_total += b2
        bleu3_total += b3
        bleu4_total += b4
        count += 1
    return {
        "BLEU-1": round(bleu1_total/count, 4),
        "BLEU-2": round(bleu2_total/count, 4),
        "BLEU-3": round(bleu3_total/count, 4),
        "BLEU-4": round(bleu4_total/count, 4)
    }

# ========== 内置CIDEr实现 ==========
def compute_cider(pred_list, ref_dict, n=4, sigma=6.0):
    def precook(s):
        words = s.lower().split()
        counts = defaultdict(int)
        for k in range(1, n+1):
            for i in range(len(words)-k+1):
                ngram = tuple(words[i:i+k])
                counts[ngram] += 1
        return counts

    all_ngrams = set()
    ref_counts = {}
    for imgid, ref_sents in ref_dict.items():
        ref_counts[imgid] = [precook(s) for s in ref_sents]
        for rc in ref_counts[imgid]:
            all_ngrams.update(rc.keys())
    df = defaultdict(int)
    for ng in all_ngrams:
        for imgid in ref_counts:
            for rc in ref_counts[imgid]:
                if ng in rc:
                    df[ng] +=1
                    break
    N = len(ref_counts)

    score_sum = 0.0
    count = 0
    for item in pred_list:
        imgid = item["image_id"]
        pred = item["generated_caption"]
        pred_cnt = precook(pred)
        ref_cnts = ref_counts[imgid]

        vec_pred = defaultdict(float)
        for ng, cnt in pred_cnt.items():
            idf = math.log(N / (df[ng] + 1)) if df[ng]>0 else 0
            vec_pred[ng] = cnt * idf
        norm_pred = math.sqrt(sum(v*v for v in vec_pred.values()))

        sims = []
        for rc in ref_cnts:
            vec_ref = defaultdict(float)
            for ng, cnt in rc.items():
                idf = math.log(N / (df[ng] +1)) if df[ng]>0 else 0
                vec_ref[ng] = cnt * idf
            norm_ref = math.sqrt(sum(v*v for v in vec_ref.values()))
            dot = 0
            for ng in vec_pred:
                if ng in vec_ref:
                    dot += vec_pred[ng] * vec_ref[ng]
            if norm_pred>0 and norm_ref>0:
                sim = dot / (norm_pred * norm_ref)
            else:
                sim = 0
            sims.append(sim)
        score = max(sims) if sims else 0
        score_sum += score
        count +=1
    cider = score_sum / count * 10
    return {"CIDEr": round(cider,4)}

def main(ref_path, pred_path):
    ref_data = load_json(ref_path)
    pred_data = load_json(pred_path)
    ref_dict = {}
    for d in ref_data:
        ref_dict[d["image_id"]] = d["captions"]
    bleu_res = compute_bleu(pred_data, ref_dict)
    cider_res = compute_cider(pred_data, ref_dict)
    all_score = {**bleu_res, **cider_res}
    print("===== 评测结果 =====")
    for name, val in all_score.items():
        print(f"{name}: {val}")
    return all_score

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="图像描述评测脚本：BLEU + CIDEr")
    parser.add_argument("--ref", type=str, required=True, help="真值参考json路径")
    parser.add_argument("--pred", type=str, required=True, help="模型预测json路径")
    args = parser.parse_args()
    main(args.ref, args.pred)
