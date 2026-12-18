"""소형 Conformer. 단어 인식(임베딩 + 코사인 분류)과 프레임별 상태(수어/전환/멈춤) 헤드를 가진다.

입력은 preprocess_v2.extract()의 hands_body (T, FEAT_DIM)이고, 길이가 다른 클립은 mask로 구분한다.
블록: FFN/2 -> 자기주의(패딩 마스크) -> 깊이별 1D 합성곱 + BatchNorm + SiLU -> FFN/2 -> LayerNorm
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

STATES = ("sign", "transition", "pause")
EMB_DIM = 128
COS_SCALE = 16.0


class DropPath(nn.Module):
    def __init__(self, p: float):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty(x.shape[0], *([1] * (x.dim() - 1))).bernoulli_(keep)
        return x * mask / keep


class FeedForward(nn.Module):
    def __init__(self, d: int, drop: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.SiLU(), nn.Dropout(drop),
            nn.Linear(4 * d, d), nn.Dropout(drop),
        )

    def forward(self, x):
        return self.net(x)


class ConvModule(nn.Module):
    def __init__(self, d: int, kernel: int, drop: float):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.dw = nn.Conv1d(d, d, kernel, padding=kernel // 2, groups=d)
        self.bn = nn.BatchNorm1d(d)
        self.act = nn.SiLU()
        self.pw = nn.Conv1d(d, d, 1)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):  # x (B, T, d), mask (B, T) bool
        m = mask[..., None].to(x.dtype)
        h = self.norm(x) * m          # 패딩 위치를 0으로 두어 실제 프레임이 패딩을 보지 않게 한다
        h = self.dw(h.transpose(1, 2))
        h = self.act(self.bn(h))
        h = self.pw(h).transpose(1, 2)
        return self.drop(h) * m


class ConformerBlock(nn.Module):
    def __init__(self, d: int, heads: int, kernel: int, drop: float, dp: float):
        super().__init__()
        self.ff1 = FeedForward(d, drop)
        self.attn_norm = nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.conv = ConvModule(d, kernel, drop)
        self.ff2 = FeedForward(d, drop)
        self.out_norm = nn.LayerNorm(d)
        self.dp = DropPath(dp)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        m = mask[..., None].to(x.dtype)
        x = x + 0.5 * self.dp(self.ff1(x))
        h = self.attn_norm(x)
        a, _ = self.attn(h, h, h, key_padding_mask=~mask, need_weights=False)
        x = x + self.dp(self.drop(a))
        x = x + self.dp(self.conv(x, mask))
        x = x + 0.5 * self.dp(self.ff2(x))
        return self.out_norm(x) * m


class ConformerLite(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, d: int = 192, blocks: int = 4, heads: int = 4,
                 kernel: int = 17, drop_path: float = 0.1, dropout: float = 0.1):
        super().__init__()
        self.cfg = dict(input_dim=input_dim, num_classes=num_classes, d=d, blocks=blocks, heads=heads,
                        kernel=kernel, drop_path=drop_path, dropout=dropout)
        self.inp = nn.Sequential(nn.Linear(input_dim, d), nn.LayerNorm(d))
        rates = [drop_path * i / max(blocks - 1, 1) for i in range(blocks)]
        self.blocks = nn.ModuleList([ConformerBlock(d, heads, kernel, dropout, r) for r in rates])
        self.pool_score = nn.Linear(d, 1)
        self.emb = nn.Linear(d, EMB_DIM)
        self.weight = nn.Parameter(torch.randn(num_classes, EMB_DIM) * 0.01)  # 코사인 분류기 가중치
        self.state = nn.Linear(d, len(STATES))

    def encode(self, x, mask):
        """프레임별 표현 (B, T, d). 패딩 위치는 0이다."""
        mask = mask.bool()
        h = self.inp(x) * mask[..., None].to(x.dtype)
        for blk in self.blocks:
            h = blk(h, mask)
        return h

    def pool(self, h, mask):
        """mask가 True인 프레임끼리만 주의 풀링해 단어 logits와 임베딩을 만든다. 문장 안의 구간을 따로 볼 때 쓴다."""
        mask = mask.bool()
        score = self.pool_score(h).squeeze(-1).masked_fill(~mask, float("-inf"))
        w = torch.softmax(score, dim=1)
        pooled = (w[..., None] * h).sum(dim=1)
        emb = F.normalize(self.emb(pooled), dim=-1)
        logits = COS_SCALE * emb @ F.normalize(self.weight, dim=-1).t()
        return logits, emb

    def forward(self, x, mask):
        """x (B, T, input_dim), mask (B, T) bool. 반환: (단어 logits (B, C), 임베딩 (B, 128), 상태 logits (B, T, 3))"""
        mask = mask.bool()
        h = self.encode(x, mask)
        logits, emb = self.pool(h, mask)
        return logits, emb, self.state(h)
