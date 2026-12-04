# C 模块：解码器模型（核心改进）

课题二《图像描述生成》成员 C 负责部分。遵循分工方案"桩数据并行"原则，  
本模块在拿到 A 的真实数据 / B 的真实特征**之前**已完成独立开发与端到端验证。

## 文件清单

| 文件                       | 说明                                                             |
| ------------------------ | -------------------------------------------------------------- |
| `baseline.py`            | **LSTM 基线**：CNN-LSTM 编码器-解码器（图像特征初始化 LSTM 状态）                  |
| `attention.py`           | **改进版 1**：Bahdanau 软注意力解码器（Show, Attend and Tell 风格）           |
| `transformer_decoder.py` | **改进版 2**：Transformer 解码器（因果自注意力 + 图像交叉注意力）                    |
| `train.py`               | 统一训练循环：teacher forcing + 交叉熵（忽略 `<pad>`）+ 梯度裁剪，loss/ppl 日志 CSV |
| `generate.py`            | 推理脚本：默认贪心解码，留有 B 的 beam search 调用钩子，输出契约 JSON                  |
| `vocab.py`               | 词表加载器（读取 A 产出的 `vocab.json`）                                   |
| `stub_data.py`           | 桩数据生成器：按接口契约生成假 manifest / vocab / features.h5                 |
| `pred_baseline.json` 等   | 桩数据端到端验证的示例输出                                                  |

## 接口契约（对齐分工方案第 1 周定死版本）

- 输入：数据清单 `[{image_id, image_path, captions[]}]`（A）、`vocab.json` 含 `<pad> <start> <end> <unk>`（A）、`features.h5` key=image_id，value=固定维度向量（B）
- 输出：预测 JSON `[{image_id, generated_caption}]`（供 D 的 BLEU/CIDEr 评测脚本）

## 快速复现

```bash
python3 stub_data.py                       # 生成桩数据
python3 train.py --arch baseline    --epochs 10 --out-dir ckpt_baseline
python3 train.py --arch attention   --epochs 10 --out-dir ckpt_attention
python3 train.py --arch transformer --epochs 10 --out-dir ckpt_transformer
python3 generate.py --ckpt ckpt_attention/model.pt --out predictions.json
# B 的 beam_search.py 放入本目录后：
python3 generate.py --ckpt ckpt_baseline/model.pt --beam 5 --out predictions_beam.json
```

真实数据到位后，把 `--manifest/--features/--vocab` 换成 A、B 的产物即可，代码零改动。

## 设计要点（写报告可引用）

1. **特征形态兼容**：注意力与 Transformer 解码器同时支持全局向量 `(B, 2048)` 与空间特征  
   `(B, 49, 2048)`。全局向量通过低秩分解扩展为 49 个"伪区域"参与注意力；若 B 后续改提  
   空间特征，无需改代码即可切换，且注意力权重天然可用于 D 的可视化。
2. **三种架构统一训练接口**：`train.py` 一个脚本管三个模型，保证消融实验公平（相同  
   batch、lr、teacher forcing、梯度裁剪），D 的消融实验（有无注意力、解码器对比）直接可用。
3. **beam search 钩子**：按分工归 B 实现，`generate.py` 尝试导入 `beam_search.beam_search_decode`，  
   未找到则回退贪心并提示，接口不会阻塞。

## 桩数据端到端验证结果（2024，本机 CPU）

三种架构各训练 5 个 epoch 均正常收敛（loss 单调下降，ppl 3~4）：  
baseline 4.0M 参数、attention 11.8M 参数、transformer 13.7M 参数；  
推理输出 JSON 均符合契约；注意力权重归一化校验通过。

## 个人贡献陈述（报告开头用，课程硬性要求，正式版按实际填）

> 本人在团队中负责文本生成模型（解码器）部分：① 实现了 CNN-LSTM 编码器-解码器基线；  
> ② 独立设计并实现了两种改进解码器——Bahdanau 软注意力 LSTM 与 Transformer 解码器，  
> 并将二者统一到同一训练框架下以支持公平的消融对比；③ 负责训练循环、损失函数设计  
> （交叉熵 + pad 掩码）、调参与 checkpoint 管理；④ 编写了推理生成脚本，输出符合团队  
> 评测契约的预测 JSON。基线搭建由成员 B 协助，beam search 等生成策略由成员 B 提供。

## 待办（等队友交付后）

- [ ] 拿到 A 的真实数据清单/词表 → 用 COCO 子集正式训练
- [ ] 拿到 B 的 `features.h5`（可考虑让 B 加提空间特征版本）→ 正式训练 + 调参
- [ ] 与 D 对齐评测脚本后，跑基线 vs 改进版对比实验，记录数据进报告
