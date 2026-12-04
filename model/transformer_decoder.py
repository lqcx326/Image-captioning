"""改进版解码器 2：Transformer 解码器（成员 C 的核心改进之二）。

课程建议中的 "Transformer-based decoder"。图像特征（B 产出）作为 memory token，
文本侧为因果自注意力 + 图像交叉注意力。

兼容两种特征形态：
- (B, feat_dim)：全局向量 → 投影为 M 个 memory token（默认 M=1，可调）；
- (B, K, feat_dim)：真实空间特征 → 每个 patch 一个 memory token。
"""

import math

import torch
import torch.nn as nn

from vocab import PAD


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TransformerCaptioner(nn.Module):
    def __init__(self, vocab_size: int, feat_dim: int = 2048,
                 d_model: int = 512, nhead: int = 8,
                 num_layers: int = 3, num_memory_tokens: int = 1,
                 ff_dim: int = 2048, dropout: float = 0.1, pad_id: int = 0):
        super().__init__()
        self.pad_id = pad_id
        self.d_model = d_model
        self.num_memory_tokens = num_memory_tokens
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model)
        self.feat_proj = nn.Linear(feat_dim, d_model)
        self.memory_expand = nn.Parameter(torch.randn(num_memory_tokens, feat_dim) * 0.02)

        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=ff_dim,
            dropout=dropout, batch_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=num_layers)
        self.out = nn.Linear(d_model, vocab_size)

    def _memory(self, feats: torch.Tensor) -> torch.Tensor:
        if feats.dim() == 3:                       # 空间特征 (B, K, feat_dim)
            return self.feat_proj(feats)
        m = self.memory_expand.to(feats.dtype)     # (M, feat_dim)
        mem = feats.unsqueeze(1) * m.unsqueeze(0)  # (B, M, feat_dim) 逐 token 缩放
        return self.feat_proj(mem)

    def forward(self, feats: torch.Tensor, captions_in: torch.Tensor) -> torch.Tensor:
        """feats: (B, feat_dim) 或 (B, K, feat_dim); captions_in: (B, L-1)。"""
        memory = self._memory(feats)                                   # (B, M, d)
        x = self.pos(self.embed(captions_in) * math.sqrt(self.d_model))

        L = captions_in.size(1)
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        tgt_key_pad = captions_in == self.pad_id                       # (B, L)
        mem_key_pad = torch.zeros(feats.size(0), memory.size(1),
                                  dtype=torch.bool, device=x.device)
        out = self.decoder(
            x, memory, tgt_mask=causal,
            tgt_key_padding_mask=tgt_key_pad, memory_key_padding_mask=mem_key_pad,
        )
        return self.out(out)

    @torch.no_grad()
    def generate(self, feats: torch.Tensor, start_id: int, end_id: int,
                 max_len: int = 20) -> torch.Tensor:
        device = feats.device
        bsz = feats.size(0)
        memory = self._memory(feats)
        mem_key_pad = torch.zeros(bsz, memory.size(1), dtype=torch.bool, device=device)
        seq = torch.full((bsz, 1), start_id, dtype=torch.long, device=device)
        done = torch.zeros(bsz, dtype=torch.bool, device=device)
        for _ in range(max_len):
            L = seq.size(1)
            causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=device), 1)
            x = self.pos(self.embed(seq) * math.sqrt(self.d_model))
            out = self.decoder(x, memory, tgt_mask=causal, memory_key_padding_mask=mem_key_pad)
            nxt = self.out(out[:, -1]).argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, nxt], dim=1)
            done |= nxt.squeeze(1) == end_id
            if done.all():
                break
        return seq[:, 1:]  # 去掉 <start>
