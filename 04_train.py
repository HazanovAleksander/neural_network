"""Шаг 4. Обучаем модель: она читает текст из data/processed и учится предсказывать следующий токен.

Запуск:  .venv/bin/python -I 04_train.py --preset mps --time-min 30
         .venv/bin/python -I 04_train.py --smoke        # короткая проверка, что всё работает

Что происходит на каждом шаге:
  1) берём случайные отрезки текста по block_size токенов;
  2) модель для каждой позиции предсказывает следующий токен — считаем, насколько она ошиблась (loss);
  3) backward: считаем, как изменить каждый вес, чтобы ошибка уменьшилась;
  4) оптимизатор AdamW делает шаг в эту сторону.
"""

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # чтобы видеть config.py и model.py при запуске с -I

import numpy as np
import torch

from config import (BETAS, DATA_PROCESSED, DROPOUT, GRAD_CLIP, MIN_LR_FRAC, OUT, PRESETS, WARMUP_FRAC,
                    WEIGHT_DECAY, arch, header, interpreter)
from model import GPT, GPTConfig, num_parameters

EVAL_BATCHES = 4  # сколько порций текста уходит на каждую проверку
N_EVALS = 12  # сколько раз за обучение проверяем модель на отложенном тексте


def parse_args():
    default_preset = "mps" if torch.backends.mps.is_available() else "cpu"
    parser = argparse.ArgumentParser(description="Обучает модель на текстах из data/processed")
    parser.add_argument("--preset", choices=sorted(PRESETS), default=default_preset,
                        help="размеры модели и пакета (см. config.py); по умолчанию — что доступно")
    parser.add_argument("--device", choices=["cpu", "mps"], help="где считать (по умолчанию — как у пресета)")
    parser.add_argument("--time-min", type=float, default=30, help="сколько минут обучать")
    parser.add_argument("--max-steps", type=int, help="обучать ровно столько шагов, не ориентируясь на время")
    parser.add_argument("--out", help="имя папки в out/ для результатов (по умолчанию — имя пресета)")
    parser.add_argument("--smoke", action="store_true", help="короткая проверка: 30 шагов в папку out/smoke")
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def load_tokens(name):
    return torch.from_numpy(np.load(DATA_PROCESSED / f"{name}.npy").astype(np.int64))


def get_batch(data, block_size, batch_size, device):
    """Случайные отрезки текста: x — токены [i : i + block_size], y — те же токены на один вперёд."""
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


def fixed_batches(data, block_size, batch_size, n_batches):
    """Те же порции отрезков, что и в прошлый раз: раскладываем их равномерно по всему тексту.
    Так цифры проверки можно сравнивать от шага к шагу."""
    starts = torch.linspace(0, len(data) - block_size - 1, n_batches * batch_size).long()
    for b in range(n_batches):
        ix = starts[b * batch_size:(b + 1) * batch_size]
        x = torch.stack([data[i:i + block_size] for i in ix])
        y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix])
        yield x, y


@torch.no_grad()
def evaluate(model, data, p, device):
    """Средний loss на отложенном тексте. Проверочный текст модель никогда не видела —
    именно он показывает, научилась ли она, а не просто запомнила обучающие куски."""
    was_training = model.training
    model.eval()  # выключаем dropout: проверяем модель «в собранном виде»
    total = 0.0
    for x, y in fixed_batches(data, p["block_size"], p["batch_size"], EVAL_BATCHES):
        total += model.loss(x.to(device), y.to(device)).item()
    model.train(was_training)
    return total / EVAL_BATCHES


def make_optimizer(model, base_lr):
    """AdamW. Веса слегка «утягиваем» к нулю, а сдвиги и LayerNorm — нет (стандартный приём)."""
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.requires_grad:
            (no_decay if param.ndim < 2 else decay).append(param)
    groups = [{"params": decay, "weight_decay": WEIGHT_DECAY},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=base_lr, betas=BETAS)


def lr_at(step, max_steps, base_lr):
    """Скорость обучения: сначала плавно вырастает с нуля, потом плавно опускается по косинусу."""
    warmup = max(1, int(max_steps * WARMUP_FRAC))
    if step < warmup:
        return base_lr * (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, max_steps - warmup))
    return base_lr * (MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * progress)))


def train_step(model, opt, data, p, device):
    """Один шаг обучения. Возвращает средний loss по обработанным порциям текста."""
    opt.zero_grad(set_to_none=True)
    total = 0.0
    for _ in range(p["grad_accum"]):  # несколько порций подряд, прежде чем сделать шаг
        x, y = get_batch(data, p["block_size"], p["batch_size"], device)
        loss = model.loss(x, y) / p["grad_accum"]
        loss.backward()
        total += loss.item()
    torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    opt.step()
    return total


def calibrate(vocab_size, data, p, device):
    """Сколько секунд занимает один шаг. Меряем на одноразовой случайной модели."""
    model = GPT(GPTConfig(vocab_size, p["block_size"], p["n_layer"], p["n_head"], p["n_embd"])).to(device)
    opt = make_optimizer(model, p["lr"])
    for _ in range(2):  # GPU компилирует программы — первые шаги медленнее
        train_step(model, opt, data, p, device)
    if device == "mps":
        torch.mps.synchronize()
    t0 = time.time()
    for _ in range(4):
        train_step(model, opt, data, p, device)
    if device == "mps":
        torch.mps.synchronize()
    return (time.time() - t0) / 4


def save_checkpoint(path, model, cfg, **meta):
    # веса копируем на процессор: такой файл откроется и на компьютере без GPU
    torch.save({"model": {k: v.cpu() for k, v in model.state_dict().items()},
                "config": asdict(cfg), **meta}, path)


def fmt(sec):
    return f"{int(sec // 60)}:{int(sec % 60):02d}"


def main():
    args = parse_args()
    p = PRESETS[args.preset]
    default_device = "mps" if torch.backends.mps.is_available() else "cpu"
    device = args.device or (args.preset if args.preset in ("cpu", "mps") else default_device)
    if device == "mps" and not torch.backends.mps.is_available():
        sys.exit("GPU (MPS) недоступен: запустите с --preset cpu")

    meta = json.loads((DATA_PROCESSED / "meta.json").read_text(encoding="utf-8"))
    train_data, val_data = load_tokens("train"), load_tokens("val")
    cfg = GPTConfig(vocab_size=meta["vocab_size"], block_size=p["block_size"], n_layer=p["n_layer"],
                    n_head=p["n_head"], n_embd=p["n_embd"], dropout=DROPOUT)
    for split_name, split_data in (("train", train_data), ("val", val_data)):
        if len(split_data) <= cfg.block_size + 1:
            sys.exit(f"Слишком мало токенов в {split_name} ({len(split_data)}): "
                     f"нужно больше block_size + 1 ({cfg.block_size + 1})")
    run_dir = OUT / (args.out or ("smoke" if args.smoke else args.preset))
    run_dir.mkdir(parents=True, exist_ok=True)

    header("📚 ТЕКСТ")
    print(f"   Обучение: {len(train_data):,} токенов | проверка: {len(val_data):,} токенов | "
          f"словарь: {cfg.vocab_size}")

    header("🤖 МОДЕЛЬ")
    torch.manual_seed(args.seed)
    model = GPT(cfg).to(device)
    model.train()
    print(f"   Пресет {args.preset}, устройство {device} (архитектура {arch()})")
    print(f"   {cfg.n_layer} слоёв, {cfg.n_head} голов, размерность {cfg.n_embd}, "
          f"контекст {cfg.block_size} токенов")
    print(f"   {num_parameters(model) / 1e6:.2f} млн параметров")

    tokens_per_step = p["batch_size"] * p["block_size"] * p["grad_accum"]
    timed = not args.smoke and args.max_steps is None  # ориентируемся на время, а не на число шагов
    budget = args.time_min * 60
    if args.smoke:
        max_steps = args.max_steps or 30
    else:
        sec_per_step = calibrate(cfg.vocab_size, train_data, p, device)
        max_steps = int(budget / sec_per_step)
        if args.max_steps:
            max_steps = min(max_steps, args.max_steps)
        print(f"   Один шаг занимает {sec_per_step:.2f} с -> за {args.time_min:.0f} минут выйдет "
              f"около {max_steps} шагов (число шагов будет подогнано по ходу обучения)")
    log_every = max(1, max_steps // 60)
    eval_every = log_every * max(1, max_steps // (N_EVALS * log_every))  # кратно log_every: проверка попадает в лог

    initial = evaluate(model, val_data, p, device)
    print(f"   Loss до обучения: {initial:.3f} (ln({cfg.vocab_size}) = {math.log(cfg.vocab_size):.3f} — "
          f"столько ошибается модель со случайными весами)")

    header("🏋️ ОБУЧЕНИЕ")
    opt = make_optimizer(model, p["lr"])
    start, best_val, final_val = time.time(), float("inf"), initial
    recent = []  # loss последних шагов — усредняем, чтобы строка не дёргалась
    step = 0
    with open(run_dir / "log.csv", "w", newline="", encoding="utf-8") as f:
        log = csv.writer(f)
        log.writerow(["step", "train_loss", "val_loss", "lr", "tokens_per_sec", "seconds"])
        while step < max_steps:
            lr = lr_at(step, max_steps, p["lr"])
            for group in opt.param_groups:
                group["lr"] = lr
            recent.append(train_step(model, opt, train_data, p, device))
            step += 1
            if step % log_every and step < max_steps:
                continue

            elapsed = time.time() - start
            if timed and step < max_steps:
                # Устройство может считать быстрее или медленнее, чем в начале. Смотрим, сколько шагов
                # выйдет при текущей скорости, и подгоняем под это общее число шагов и расписание
                # скорости обучения — тогда обучение закончится близко к заданному времени.
                max_steps = max(step + 1, int(step * budget / elapsed))
            is_last = step >= max_steps
            note, val_loss = "", ""
            if step % eval_every == 0 or is_last:
                val_loss = evaluate(model, val_data, p, device)
                final_val = val_loss
                note = f" | проверка {val_loss:.3f}"
                if val_loss < best_val:
                    best_val = val_loss
                    save_checkpoint(run_dir / "ckpt_best.pt", model, cfg, step=step, val_loss=val_loss)
                    note += " ✅ лучший"
            mean_loss = sum(recent) / len(recent)
            log.writerow([step, f"{mean_loss:.4f}", f"{val_loss:.4f}" if val_loss != "" else "",
                          f"{lr:.3e}", f"{tokens_per_step * step / elapsed:.0f}", f"{elapsed:.0f}"])
            f.flush()
            print(f"   шаг {step:>5}/{max_steps} | loss {mean_loss:.3f}{note} | lr {lr:.2e} | "
                  f"{tokens_per_step * step / elapsed:,.0f} ток/с | прошло {fmt(elapsed)}", flush=True)
            recent = []

    save_checkpoint(run_dir / "ckpt_last.pt", model, cfg, step=step, val_loss=final_val)

    header("🏁 ИТОГ")
    print(f"   Шагов: {step}, токенов прочитано: {step * tokens_per_step:,}, время: {fmt(time.time() - start)}")
    print(f"   Проверочный loss: до обучения {initial:.3f} -> после {final_val:.3f} (лучший {best_val:.3f})")
    print(f"   Perplexity (во сколько раз модель точнее случайного угадывания): "
          f"{math.exp(initial):.0f} -> {math.exp(final_val):.1f}")
    print(f"   Лучшая модель: {run_dir / 'ckpt_best.pt'}")
    print(f"   Примеры текста:  {interpreter()} -I 05_generate.py --ckpt {run_dir / 'ckpt_best.pt'}")


if __name__ == "__main__":
    main()
