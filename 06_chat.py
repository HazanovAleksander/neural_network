"""Шаг 6. Разговор с моделью: вы вводите начало фразы — модель дописывает её по-своему.

Это не чат-бот. Модель не отвечает на вопросы и не выполняет просьбы: она умеет только угадывать
следующий кусочек текста так, как написали бы классики. Чтобы в ответ вышла реплика, свою фразу
пишите так же, как в книгах:  -- Скажи мне,   или   Утро было морозное.
Запуск:  bash run.sh 06_chat.py                                   # лучшая из обученных моделей
         bash run.sh 06_chat.py --ckpt out/mps/ckpt_best.pt --temperature 1.0
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # чтобы видеть config.py, model.py, tokenizer.py при запуске с -I

import torch

from config import DATA_PROCESSED, OUT, header
from model import GPT, GPTConfig
from tokenizer import BPETokenizer

EXIT_WORDS = ("", "выход", "exit", "q", "quit")  # что ввести, чтобы закончить


def parse_args():
    parser = argparse.ArgumentParser(description="Разговор с моделью: она дописывает введённые фразы")
    parser.add_argument("--ckpt", help="файл чекпоинта; по умолчанию — лучшая модель среди прогонов в out/")
    parser.add_argument("--device", choices=["cpu", "mps"], help="по умолчанию — GPU, если он есть")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--max-repeat", type=int, default=3,
                        help="сколько раз подряд может идти один и тот же токен (3 сохраняет многоточие)")
    parser.add_argument("--temperature", type=float, default=0.8, help="<1 — предсказуемее, >1 — смелее")
    parser.add_argument("--top-k", type=int, default=50, help="выбираем только среди k самых вероятных токенов")
    parser.add_argument("--seed", type=int, help="зафиксировать случайность: одинаковый ввод даёт одинаковый ответ")
    return parser.parse_args()


def find_best_checkpoint():
    """Чекпоинт с наименьшим loss на проверке среди прогонов в out/ (пробный прогон не считается)."""
    best = None
    for path in sorted(OUT.glob("*/ckpt_best.pt")):
        if path.parent.name != "smoke":
            val_loss = torch.load(path, map_location="cpu", weights_only=True)["val_loss"]
            if best is None or val_loss < best[0]:
                best = (val_loss, path)
    return best[1] if best else None


def continue_text(model, tok, prompt, device, args):
    ids = torch.tensor([tok.encode(prompt)]).to(device)
    out = model.generate(ids, args.max_new_tokens, temperature=args.temperature, top_k=args.top_k,
                         max_repeat=args.max_repeat)
    return tok.decode(out[0].tolist())


def main():
    args = parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    ckpt_path = Path(args.ckpt) if args.ckpt else find_best_checkpoint()
    if ckpt_path is None or not ckpt_path.is_file():
        sys.exit("Чекпоинт не найден: сначала обучите модель —  bash run.sh 04_train.py --time-min 30")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    tok = BPETokenizer.load(DATA_PROCESSED / "tokenizer.json")
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model = GPT(GPTConfig(**ckpt["config"])).to(device).eval()
    model.load_state_dict(ckpt["model"])

    header("🤖 МОДЕЛЬ")
    print(f"   Чекпоинт: {ckpt_path} (обучена на шаге {ckpt['step']}, проверочный loss {ckpt['val_loss']:.3f})")
    print(f"   Устройство: {device}, температура {args.temperature}, top-k {args.top_k}")

    header("💬 РАЗГОВОР")
    print("   Модель не отвечает на вопросы, а дописывает текст за классиков.")
    print("   Пишите фразу как в книгах, например:  -- Скажи мне,   или   Утро было морозное.")
    print("   Пробел в конце не нужен. Пустая строка или «выход» — закончить.\n")
    while True:
        try:
            prompt = input("Вы> ").strip()
        except (EOFError, KeyboardInterrupt):  # Ctrl-D или Ctrl-C
            print()
            break
        if prompt.lower() in EXIT_WORDS:
            break
        text = continue_text(model, tok, prompt, device, args)
        print(f"Модель> {text[len(prompt):].strip()}\n")


if __name__ == "__main__":
    main()
