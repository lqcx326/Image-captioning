"""成员 B：beam search 解码策略，供 C 的 generate.py 调用。

契约：
    seqs = beam_search_decode(model, feats, vocab, beam_k, max_len)

- model：C 的 baseline / attention / transformer 任意一个，需实现
  forward(feats, captions_in) -> (B, L, vocab_size)
- feats：B 产出的特征张量，(B, feat_dim) 或 (B, K, feat_dim)
- vocab：C 的 Vocabulary 对象，或 A 产出的扁平 dict / {"itos","stoi"} dict
- 返回：长度为 B 的列表，每项是一维 LongTensor（不含 <start>，含 <end>），
  可直接交给 vocab.decode(seq.tolist()) 转成字符串

实现说明：
使用模型 forward 对整段前缀重新打分，而不是增量维护 hidden state，
这样对三种架构完全一致；课程规模下开销可接受。
"""

import torch


def _token_id(vocab, attr, token, default):
    if hasattr(vocab, attr):
        return getattr(vocab, attr)
    if isinstance(vocab, dict):
        if token in vocab:
            return vocab[token]
        for key in ("stoi", "word2idx"):
            stoi = vocab.get(key)
            if isinstance(stoi, dict) and token in stoi:
                return stoi[token]
    return default


def _special_ids(vocab):
    return (
        _token_id(vocab, "start_id", "<start>", 1),
        _token_id(vocab, "end_id", "<end>", 2),
        _token_id(vocab, "pad_id", "<pad>", 0),
    )


@torch.no_grad()
def beam_search_decode(model, feats, vocab, beam_k=5, max_len=20,
                       length_penalty=0.6):
    """批量 beam search；返回与 feats 批次一一对应的 id 序列列表。"""
    start_id, end_id, pad_id = _special_ids(vocab)
    bsz = feats.size(0)
    k = max(1, int(beam_k))
    max_len = max(1, int(max_len))
    device = feats.device

    # 每个样本保留 k 条候选；第 0 个 token 固定为 <start>
    seqs = torch.full((bsz * k, max_len + 1), pad_id, dtype=torch.long, device=device)
    seqs[:, 0] = start_id
    scores = torch.zeros(bsz * k, dtype=torch.float32, device=device)
    lengths = torch.ones(bsz * k, dtype=torch.float32, device=device)
    done = torch.zeros(bsz * k, dtype=torch.bool, device=device)

    feats_rep = feats.repeat_interleave(k, dim=0)

    for step in range(max_len):
        prefix = seqs[:, : step + 1]
        logits = model(feats_rep, prefix)
        if isinstance(logits, tuple):
            logits = logits[0]
        next_logp = torch.log_softmax(logits[:, -1, :], dim=-1)

        # 已结束的候选只允许继续填 <pad>，且不再增加分数
        if bool(done.any()):
            forced = torch.full_like(next_logp, -1e9)
            forced[:, pad_id] = 0.0
            next_logp = torch.where(done.unsqueeze(1), forced, next_logp)

        candidate = (scores.unsqueeze(1) + next_logp).view(bsz, k, -1)
        top_scores, top_idx = torch.topk(candidate.view(bsz, -1), k, dim=1)

        vocab_size = next_logp.size(1)
        beam_idx = top_idx // vocab_size
        token_idx = top_idx % vocab_size
        sample_offset = torch.arange(bsz, device=device).unsqueeze(1) * k
        picked = (beam_idx + sample_offset).reshape(-1)

        seqs = seqs[picked]
        scores = top_scores.reshape(-1)
        new_token = token_idx.reshape(-1)
        seqs[:, step + 1] = new_token

        new_done = (new_token == end_id) | done[picked]
        lengths = lengths[picked] + (~new_done).float()
        done = new_done

    norm_scores = scores / torch.clamp(lengths, min=1.0) ** length_penalty
    norm_scores = norm_scores.view(bsz, k)
    # 已正常结束的候选优先，避免半截句子胜出
    adj_scores = norm_scores + done.view(bsz, k).float() * 1e3
    best = adj_scores.argmax(dim=1)

    all_seqs = seqs.view(bsz, k, -1)
    chosen = all_seqs[torch.arange(bsz, device=device), best]

    results = []
    for seq in chosen:
        ids = seq.tolist()[1:]  # 去掉 <start>
        if end_id in ids:
            ids = ids[: ids.index(end_id) + 1]
        while ids and ids[-1] == pad_id:
            ids.pop()
        results.append(torch.tensor(ids, dtype=torch.long, device=device))
    return results
