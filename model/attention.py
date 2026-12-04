"""改进版解码器 1：Bahdanau 软注意力解码器（成员 C 的核心改进之一）。

参考：Show, Attend and Tell (Xu et al., 2015)，Bahdanau additive attention。

特征兼容两种形态（接口契约 features.h5 为"固定维度向量"，因此默认形态是
全局向量；若 B 后续提供 49x2048 的空间特征，直接传 (B, 49, 2048) 即可无缝切换）：
- (B, feat_dim)：全局向量 → 通过可学习投影扩展为 K 个"伪区域"向量再参与注意力；
- (B, K, feat_dim)：真实空间特征（ResNet conv5）→ 直接参与注意力。

解码：逐步 LSTMCell + 每步计算注意力上下文，预测输入为 [词嵌入; 上下文]。
"""

import torch
import torch.nn as nn

from vocab import PAD


class BahdanauAttention(nn.Module):
    """加性注意力：score(h_t, v_i) = W_h h_t^T + W_v v_i^T, a = softmax(v_a^T tanh(...))"""

    def __init__(self, feat_dim: int, hidden_dim: int, attn_dim: int = 256):
        super().__init__()
        self.W_h = nn.Linear(hidden_dim, attn_dim, bias=False)
        self.W_v = nn.Linear(feat_dim, attn_dim, bias=False)
        self.v_a = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor, feats: torch.Tensor):
        """h: (B, hidden); feats: (B, K, D) → (context (B, D), weights (B, K))"""
        scores = self.v_a(torch.tanh(self.W_h(h).unsqueeze(1) + self.W_v(feats))).squeeze(-1)
        weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(weights.unsqueeze(1), feats).squeeze(1)
        return context, weights


class AttentionDecoder(nn.Module):
    """带 Bahdanau 注意力的 LSTM 解码器。"""

    def __init__(self, vocab_size: int, feat_dim: int = 2048,
                 embed_dim: int = 512, hidden_dim: int = 512,
                 num_regions: int = 49, region_dim: int = 512, pad_id: int = 0):
        super().__init__()
        self.pad_id = pad_id
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        # 全局特征 → K 个伪区域向量（若输入已是 (B, K, feat_dim) 则跳过）。
        # 采用低秩分解 (feat_dim→r→K*region_dim) 避免参数量爆炸。
        self.is_spatial = False
        self.expand_lowrank = 256
        self.expand1 = nn.Linear(feat_dim, self.expand_lowrank)
        self.expand2 = nn.Linear(self.expand_lowrank, num_regions * region_dim)
        self.num_regions, self.region_dim = num_regions, region_dim
        self.feat_proj = nn.Linear(feat_dim, region_dim)

        self.attn = BahdanauAttention(region_dim, hidden_dim)
        self.init_h = nn.Linear(region_dim, hidden_dim)
        self.init_c = nn.Linear(region_dim, hidden_dim)
        self.ctx_gate = nn.Linear(region_dim, embed_dim)  # 门控融合上下文
        self.lstm_cell = nn.LSTMCell(embed_dim, hidden_dim)
        self.out = nn.Sequential(
            nn.Linear(hidden_dim + region_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, vocab_size),
        )
        self.hidden_dim = hidden_dim

    def _prepare_feats(self, feats: torch.Tensor) -> torch.Tensor:
        if feats.dim() == 3:  # (B, K, feat_dim) 空间特征
            return self.feat_proj(feats)
        bsz = feats.size(0)
        v = self.expand2(torch.relu(self.expand1(feats)))
        v = v.view(bsz, self.num_regions, self.region_dim)
        return torch.relu(v)

    def forward(self, feats: torch.Tensor, captions_in: torch.Tensor) -> torch.Tensor:
        """feats: (B, feat_dim) 或 (B, K, feat_dim); captions_in: (B, L-1)。"""
        V = self._prepare_feats(feats)                    # (B, K, region_dim)
        pooled = V.mean(dim=1)                            # (B, region_dim)
        h = torch.tanh(self.init_h(pooled))
        c = torch.tanh(self.init_c(pooled))

        x = self.embed(captions_in)                       # (B, L-1, embed)
        ctx, _ = self.attn(h, V)
        x = x + torch.tanh(self.ctx_gate(ctx)).unsqueeze(1)  # 初始上下文注入

        outputs = []
        for t in range(x.size(1)):
            h, c = self.lstm_cell(x[:, t], (h, c))
            ctx, _ = self.attn(h, V)
            outputs.append(self.out(torch.cat([h, ctx], dim=-1)))
        return torch.stack(outputs, dim=1)

    @torch.no_grad()
    def generate(self, feats: torch.Tensor, start_id: int, end_id: int,
                 max_len: int = 20):
        """贪心解码；额外返回最后一步注意力权重 (B, K)，供 D 做可视化。"""
        device = feats.device
        bsz = feats.size(0)
        V = self._prepare_feats(feats)
        pooled = V.mean(dim=1)
        h = torch.tanh(self.init_h(pooled))
        c = torch.tanh(self.init_c(pooled))
        ctx, _ = self.attn(h, V)

        token = torch.full((bsz,), start_id, dtype=torch.long, device=device)
        done = torch.zeros(bsz, dtype=torch.bool, device=device)
        seqs, last_weights = [], None
        for _ in range(max_len):
            x = self.embed(token) + torch.tanh(self.ctx_gate(ctx))
            h, c = self.lstm_cell(x, (h, c))
            ctx, weights = self.attn(h, V)
            last_weights = weights
            nxt = self.out(torch.cat([h, ctx], dim=-1)).argmax(dim=-1)
            seqs.append(nxt.unsqueeze(1))
            done |= nxt == end_id
            if done.all():
                break
            token = torch.where(done, torch.full_like(nxt, self.pad_id), nxt)
        return torch.cat(seqs, dim=1), last_weights
