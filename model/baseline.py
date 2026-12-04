"""基线模型：CNN-LSTM 编码器-解码器（成员 C，成员 B 协助）。

由于特征提取由 B 完成（features.h5，key=image_id，value=固定维度向量），
这里的"编码器"只负责把预提取的全局特征向量投影到解码器空间
（等价于 Show and Tell 的 encoder projection）。

解码器：单层 LSTM，用图像特征初始化 h0/c0，teacher forcing 训练。

接口：
    model = BaselineModel(vocab_size, feat_dim=2048, embed_dim=512, hidden_dim=512)
    logits = model(features, captions_in)      # 训练
    seq    = model.generate(features, max_len) # 贪心解码（beam search 由 B 提供，见 generate.py）
"""

import torch
import torch.nn as nn

from vocab import PAD


class EncoderProjection(nn.Module):
    """把 B 产出的固定维度全局特征投影为解码器所需的内部表示。"""

    def __init__(self, feat_dim: int = 2048, out_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feat_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
        )

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        return self.net(feats)


class BaselineModel(nn.Module):
    """CNN-LSTM 编码器-解码器基线。"""

    def __init__(self, vocab_size: int, feat_dim: int = 2048,
                 embed_dim: int = 512, hidden_dim: int = 512, pad_id: int = 0):
        super().__init__()
        self.pad_id = pad_id
        self.encoder = EncoderProjection(feat_dim, embed_dim)
        # 用图像特征分别初始化 LSTM 的 h 和 c
        self.init_h = nn.Linear(embed_dim, hidden_dim)
        self.init_c = nn.Linear(embed_dim, hidden_dim)
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.out = nn.Linear(hidden_dim, vocab_size)

    def _init_state(self, feats: torch.Tensor):
        e = self.encoder(feats)
        return torch.tanh(self.init_h(e)), torch.tanh(self.init_c(e))

    def forward(self, feats: torch.Tensor, captions_in: torch.Tensor) -> torch.Tensor:
        """feats: (B, feat_dim); captions_in: (B, L-1) 已去掉 <end> 的输入序列。
        返回 (B, L-1, vocab_size) 的 logits。"""
        h0, c0 = self._init_state(feats)
        x = self.embed(captions_in)
        out, _ = self.lstm(x, (h0.unsqueeze(0), c0.unsqueeze(0)))
        return self.out(out)

    @torch.no_grad()
    def generate(self, feats: torch.Tensor, start_id: int, end_id: int,
                 max_len: int = 20) -> torch.Tensor:
        """贪心解码。feats: (B, feat_dim) → 返回 (B, <=max_len) 的 id 序列。"""
        device = feats.device
        bsz = feats.size(0)
        h, c = self._init_state(feats)
        states = (h.unsqueeze(0), c.unsqueeze(0))
        token = torch.full((bsz, 1), start_id, dtype=torch.long, device=device)
        done = torch.zeros(bsz, dtype=torch.bool, device=device)
        seqs = []
        for _ in range(max_len):
            x = self.embed(token)
            out, states = self.lstm(x, states)
            nxt = self.out(out[:, -1]).argmax(dim=-1, keepdim=True)
            seqs.append(nxt)
            done |= nxt.squeeze(1) == end_id
            if done.all():
                break
            token = nxt
        return torch.cat(seqs, dim=1)
