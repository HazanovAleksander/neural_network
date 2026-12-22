"""Модель: Transformer-декодер (архитектура GPT-2), написанный с нуля на PyTorch.

Модель получает цепочку токенов и для каждой позиции предсказывает следующий токен:
  токены -> векторы (эмбеддинги токенов и позиций)
         -> N одинаковых блоков: [внимание -> FeedForward]
         -> LayerNorm -> линейный слой -> оценка для каждого токена словаря.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int  # сколько всего токенов
    block_size: int  # сколько предыдущих токенов модель видит (контекст)
    n_layer: int     # сколько блоков
    n_head: int      # сколько голов внимания
    n_embd: int      # размерность вектора, которым изображается каждый токен
    dropout: float = 0.0


class Linear(nn.Module):
    """Линейный слой: выход = вход @ веса^T + смещение.

    Вместо готового nn.Linear — умножение матриц и сложение по отдельности. На GPU (MPS) в
    виртуальной машине nn.Linear не прибавляет смещение, если строк больше одной, а умножение
    матриц и сложение считает верно. Из-за этого первые две модели обучились без смещений (см. README).
    """

    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None

    def forward(self, x):
        out = x @ self.weight.T
        return out + self.bias if self.bias is not None else out


class CausalSelfAttention(nn.Module):
    """Внимание: каждый токен «смотрит» на предыдущие токены и собирает из них смесь информации."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0
        self.n_head = cfg.n_head
        self.qkv = Linear(cfg.n_embd, 3 * cfg.n_embd)  # сразу три проекции: query, key, value
        self.proj = Linear(cfg.n_embd, cfg.n_embd)     # результат внимания обратно в размерность модели
        self.attn_drop = nn.Dropout(cfg.dropout)
        self.resid_drop = nn.Dropout(cfg.dropout)
        # Треугольная маска: позиция i видит только позиции <= i, заглядывать вперёд нельзя
        mask = torch.tril(torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool))
        self.register_buffer("mask", mask.view(1, 1, cfg.block_size, cfg.block_size), persistent=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        # Делим векторы на головы: (B, T, C) -> (B, n_head, T, C / n_head)
        head_dim = C // self.n_head
        q = q.view(B, T, self.n_head, head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, head_dim).transpose(1, 2)
        # Насколько каждому токену интересен каждый предыдущий: скалярные произведения query и key
        att = (q @ k.transpose(-2, -1)) / math.sqrt(head_dim)
        att = att.masked_fill(~self.mask[:, :, :T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)  # веса внимания: в каждой строке сумма равна 1
        att = self.attn_drop(att)
        y = att @ v  # смешиваем value предыдущих токенов с этими весами
        y = y.transpose(1, 2).contiguous().view(B, T, C)  # головы обратно в один вектор
        return self.resid_drop(self.proj(y))


class MLP(nn.Module):
    """FeedForward: два линейных слоя с нелинейностью между ними — «думает» над каждым токеном отдельно."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc = Linear(cfg.n_embd, 4 * cfg.n_embd)
        self.proj = Linear(4 * cfg.n_embd, cfg.n_embd)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x):
        return self.drop(self.proj(F.gelu(self.fc(x))))


class Block(nn.Module):
    """Один блок: внимание, затем FeedForward; вокруг каждого — остаточное соединение и LayerNorm."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)  # токен -> вектор
        self.wpe = nn.Embedding(cfg.block_size, cfg.n_embd)  # позиция -> вектор
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = Linear(cfg.n_embd, cfg.vocab_size, bias=False)  # вектор -> оценки по словарю
        self.head.weight = self.wte.weight  # как в GPT-2: одни и те же веса на входе и на выходе
        self.apply(self._init_weights)
        # Слои, которые добавляются к остаточному соединению, инициализируем мельче —
        # иначе сумма по глубине растёт и обучение идёт хуже (приём из GPT-2).
        for name, param in self.named_parameters():
            if name.endswith("proj.weight"):
                torch.nn.init.normal_(param, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layer))

    def _init_weights(self, module):
        if isinstance(module, Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx):
        """idx: (B, T) номера токенов -> оценки (логиты) следующего токена для каждой позиции, (B, T, vocab)."""
        T = idx.size(1)
        assert T <= self.cfg.block_size, f"длина входа {T} больше контекста модели {self.cfg.block_size}"
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.wte(idx) + self.wpe(pos))
        for block in self.blocks:
            x = block(x)
        return self.head(self.ln_f(x))

    def loss(self, idx, targets):
        """Насколько модель ошибается: кросс-энтропия между её оценками и настоящими следующими токенами."""
        logits = self(idx)
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, max_repeat=None,
                 repetition_penalty=None):
        """Продолжает idx на max_new_tokens вперёд, выбирая каждый токен случайно по оценкам модели.

        max_repeat — сколько раз подряд может идти один и тот же токен. Без этого ограничения модель
        иногда застревает на серии точек или дефисов: так в корпусе выглядят оглавления.
        repetition_penalty — во сколько раз понижается оценка токена, уже встречавшегося в контексте
        (1 или None — не применять). max_repeat ловит один и тот же токен подряд, штраф повторов —
        залипание на одних и тех же словах с расстановкой: «идут, идут; идут»."""
        if temperature < 0:
            raise ValueError(f"temperature должна быть >= 0, получено {temperature}")
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.cfg.block_size:]  # модель видит не больше block_size токенов
            logits = self(idx_cond)[:, -1, :]         # оценки для следующего токена
            if repetition_penalty is not None and repetition_penalty != 1.0:
                logits = logits.clone()
                for row, ctx in zip(logits, idx_cond):  # уже встречавшиеся токены — под штраф
                    seen = ctx.unique()
                    row[seen] = torch.where(row[seen] > 0, row[seen] / repetition_penalty,
                                            row[seen] * repetition_penalty)
            if max_repeat is not None and max_repeat > 0 and idx.size(1) >= max_repeat and logits.size(-1) > 1:
                last = idx[:, -1]                     # последние max_repeat токенов совпали — этот токен запрещаем
                repeat_mask = (idx[:, -max_repeat:] == last[:, None]).all(dim=1)
                if repeat_mask.any():
                    logits = logits.clone()
                    logits[repeat_mask, last[repeat_mask]] = float("-inf")
            if temperature == 0:
                idx_next = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature         # <1 — осторожнее, >1 — смелее
                if top_k is not None and top_k > 0:   # оставляем только top_k лучших вариантов
                    k = min(top_k, logits.size(-1))
                    logits = logits.masked_fill(logits < torch.topk(logits, k, dim=-1).values[..., -1, None],
                                                 float("-inf"))
                probs = F.softmax(logits, dim=-1)
                idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def num_parameters(model):
    return sum(p.numel() for p in model.parameters())
