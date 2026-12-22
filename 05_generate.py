"""Шаг 5. Просим модель продолжить фразы — и смотрим, чему она научилась.

Запуск:  .venv/bin/python -I 05_generate.py --ckpt out/mps/ckpt_best.pt

Сначала показываем, как токенайзер режет русский текст. Затем печатаем продолжения одних и тех же
фраз от необученной модели (случайные веса) и от обученной — разница видна сразу.
В конце считаем, какая доля слов в тексте обученной модели встречается в классике.
"""

import argparse
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # чтобы видеть config.py, model.py, tokenizer.py при -I

import torch

from config import DATA_PROCESSED, PROMPTS, arch, header
from model import GPT, GPTConfig
from tokenizer import BPETokenizer

WORD_RE = re.compile(r"[^\W\d_]+")  # слово из букв
DEMO_SENTENCE = "Мой дядя самых честных правил, когда не в шутку занемог, она уважать себя заставила..."


def parse_args():
    parser = argparse.ArgumentParser(description="Печатает текст, которым модель продолжает заданные фразы")
    parser.add_argument("--ckpt", required=True, help="файл чекпоинта, например out/mps/ckpt_best.pt")
    parser.add_argument("--device", choices=["cpu", "mps"], help="по умолчанию — GPU, если он есть")
    parser.add_argument("--samples", type=int, default=1, help="сколько вариантов на каждую фразу")
    parser.add_argument("--max-new-tokens", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8, help="<1 — предсказуемее, >1 — смелее")
    parser.add_argument("--top-k", type=int, default=50, help="выбираем только среди k самых вероятных токенов")
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def continue_text(model, tok, prompt, device, max_new_tokens, temperature, top_k):
    prompt_ids = tok.encode(prompt)
    ids = torch.tensor([prompt_ids]).to(device)
    out = model.generate(ids, max_new_tokens, temperature=temperature, top_k=top_k)
    return tok.decode(out[0].tolist()[len(prompt_ids):])


def real_word_share(text, corpus_words):
    """Какая доля слов текста действительно встречается в классике."""
    words = [w.lower() for w in WORD_RE.findall(text)]
    if not words:
        return 0.0, 0
    return sum(w in corpus_words for w in words) / len(words), len(words)


def main():
    args = parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    cfg = GPTConfig(**ckpt["config"])
    tok = BPETokenizer.load(DATA_PROCESSED / "tokenizer.json")
    if ckpt["config"]["vocab_size"] != tok.vocab_size:
        sys.exit(f"Модель из {args.ckpt} обучена с другим токенизатором: у неё словарь из "
                 f"{ckpt['config']['vocab_size']} токенов, у нынешнего — {tok.vocab_size}.")
    torch.manual_seed(args.seed)
    model = GPT(cfg).to(device).eval()
    model.load_state_dict(ckpt["model"])
    fresh = GPT(cfg).to(device).eval()  # необученная модель: та же архитектура, случайные веса

    header("🤖 МОДЕЛЬ")
    print(f"   Чекпоинт: {args.ckpt}")
    print(f"   Обучена на шаге {ckpt['step']}, проверочный loss {ckpt['val_loss']:.3f}, "
          f"perplexity {math.exp(ckpt['val_loss']):.1f}")
    print(f"   Устройство: {device} (архитектура {arch()}), температура {args.temperature}, top-k {args.top_k}")

    header("🔤 КАК ТОКЕНИЗАТОР РЕЖЕТ ТЕКСТ")
    pieces = tok.tokenize(DEMO_SENTENCE)
    print(f"   Текст:    {DEMO_SENTENCE}")
    print(f"   Токены ({len(pieces)}): " + " | ".join(pieces))
    print(f"   Номера:   {tok.encode(DEMO_SENTENCE)}")
    back = tok.decode(tok.encode(DEMO_SENTENCE))
    print("   Обратно в текст декодируется точно" if back == DEMO_SENTENCE
          else f"   После декодирования текст изменился (есть символы вне словаря): {back}")

    corpus_words = set()
    for name in ("train", "val"):
        with open(DATA_PROCESSED / f"{name}.txt", encoding="utf-8") as f:
            for line in f:
                corpus_words.update(w.lower() for w in WORD_RE.findall(line))

    header("📖 ДО ОБУЧЕНИЯ — СЛУЧАЙНЫЕ ВЕСА")
    before = []
    for prompt in PROMPTS:
        text = continue_text(fresh, tok, prompt, device, 60, args.temperature, args.top_k)
        before.append(text)
        print(f"\n   {prompt}[...]\n   {text.strip()}")

    header("🎓 ПОСЛЕ ОБУЧЕНИЯ")
    after = []
    for prompt in PROMPTS:
        for _ in range(args.samples):
            text = continue_text(model, tok, prompt, device, args.max_new_tokens, args.temperature, args.top_k)
            after.append(text)
            print(f"\n   {prompt}[...]\n   {text.strip()}", flush=True)

    header("📈 СКОЛЬКО НАСТОЯЩИХ СЛОВ")
    report = []
    for label, texts in (("до обучения", before), ("после обучения", after)):
        share, count = real_word_share(" ".join(texts), corpus_words)
        print(f"   {label:<15} {share:5.1%} ({count} слов)")
        report.append(f"{label}: {share:.1%} настоящих слов из классики")

    out_path = Path(args.ckpt).parent / "samples.txt"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n\n".join(f"{prompt}{text}" for prompt, text in zip(PROMPTS, before)))
        f.write("\n\n" + "=" * 60 + "\n\n")
        f.write("\n\n".join(f"{PROMPTS[i // args.samples]}{text}" for i, text in enumerate(after)))
        f.write("\n\n" + "\n".join(report) + "\n")
    print(f"\n   Примеры сохранены: {out_path}")


if __name__ == "__main__":
    main()
