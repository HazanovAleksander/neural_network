"""Шаг 6. Разговор с моделью: вы вводите начало фразы — модель дописывает её по-своему.

Это не чат-бот. Модель не отвечает на вопросы и не выполняет просьбы: она умеет только угадывать
следующий кусочек текста так, как написали бы классики. Чтобы в ответ вышла реплика, свою фразу
пишите так же, как в книгах:  — Скажи мне,   или   Утро было морозное.

Модель видит всё написанное раньше, поэтому разговор получается общим рассказом. По желанию перед
первой фразой можно дать скрытую затравку — отрывок из классики, который задаёт стиль и в вывод
не попадает.
Запуск:  bash run.sh 06_chat.py                                   # лучшая из обученных моделей
         bash run.sh 06_chat.py --ckpt out/mps/ckpt_best.pt --temperature 1.0
         bash run.sh 06_chat.py --prime-tokens 400                # со скрытой затравкой
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # чтобы видеть config.py, model.py, tokenizer.py при запуске с -I

import numpy as np
import torch

from config import DATA_PROCESSED, OUT, arch, header
from model import GPT, GPTConfig
from tokenizer import BPETokenizer

EXIT_WORDS = ("", "выход", "exit", "q", "quit")  # что ввести, чтобы закончить
SENTENCE_END = ".!?…"  # чем заканчивается законченная фраза
# Цвета в терминале: ваши слова — голубым, слова модели — розовым. Действуют, только когда вывод идёт на экран.
USER_COLOR, MODEL_COLOR, RESET_COLOR = "\033[1;36m", "\033[1;35m", "\033[0m"


def parse_args():
    parser = argparse.ArgumentParser(description="Разговор с моделью: она дописывает введённые фразы")
    parser.add_argument("--ckpt", help="файл чекпоинта; по умолчанию — лучшая модель среди прогонов в out/")
    parser.add_argument("--device", choices=["cpu", "mps"], help="по умолчанию — GPU, если он есть")
    parser.add_argument("--max-new-tokens", type=int, default=200)
    parser.add_argument("--max-repeat", type=int, default=3,
                        help="сколько раз подряд может идти один и тот же токен (3 сохраняет многоточие)")
    # Значения по умолчанию (0,8 / 50, без затравки) проверены на модели mps-big: при более низкой
    # температуре и top-k модель повторяет одни и те же слова, а с затравкой уходит в цикл.
    parser.add_argument("--temperature", type=float, default=0.8, help="<1 — предсказуемее, >1 — смелее")
    parser.add_argument("--top-k", type=int, default=50, help="выбираем только среди k самых вероятных токенов")
    parser.add_argument("--repetition-penalty", type=float, default=1.0,
                        help="штраф за повторы: оценка уже встречавшегося токена понижается "
                             "(1 — выключен; 1,1—1,3 останавливают залипание «идут, идут, идут»)")
    parser.add_argument("--prime-tokens", type=int, default=0,
                        help="скрытая затравка: столько токенов классики идёт перед первой фразой (0 — без затравки)")
    parser.add_argument("--seed", type=int, help="зафиксировать случайность: одинаковый ввод даёт одинаковый ответ")
    return parser.parse_args()


def find_best_checkpoint(vocab_size):
    """Чекпоинт с наименьшим loss на проверке среди прогонов в out/ (пробный прогон не считается).
    Подходит только модель под нынешний токенизатор: loss моделей с разными словарями сравнивать нельзя."""
    best = None
    for path in sorted(OUT.glob("*/ckpt_best.pt")):
        if path.parent.name == "smoke":
            continue
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt["config"]["vocab_size"] == vocab_size and (best is None or ckpt["val_loss"] < best[0]):
            best = (ckpt["val_loss"], path)
    return best[1] if best else None


def prime(train, n_tokens):
    """Скрытая затравка: случайный отрезок обучающего текста — модель подхватывает его стиль."""
    max_start = len(train) - n_tokens - 1
    if max_start <= 0:
        return train[:n_tokens].tolist()
    start = int(torch.randint(max_start, (1,)))
    return train[start:start + n_tokens].tolist()


def to_sentence_end(ids, tok):
    """Обрезает продолжение на последней законченной фразе, чтобы оно не обрывалось на полуслове."""
    text, last = "", 0
    for n, token in enumerate(ids, 1):
        text += tok.decode([token])
        body = text.rstrip("\"»')")
        if body and body[-1] in SENTENCE_END:
            last = n
    return ids[:last] if last else ids


def continue_text(model, ids, tok, device, args):
    """Дописывает текст, заданный токенами ids. Возвращает всё вместе: что было и что получилось."""
    out = model.generate(torch.tensor([ids]).to(device), args.max_new_tokens, temperature=args.temperature,
                         top_k=args.top_k, max_repeat=args.max_repeat,
                         repetition_penalty=args.repetition_penalty)
    return ids + to_sentence_end(out[0].tolist()[len(ids):], tok)


def main():
    args = parse_args()
    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    tok = BPETokenizer.load(DATA_PROCESSED / "tokenizer.json")
    ckpt_path = Path(args.ckpt) if args.ckpt else find_best_checkpoint(tok.vocab_size)
    if ckpt_path is None or not ckpt_path.is_file():
        sys.exit("Чекпоинт не найден: сначала обучите модель —  bash run.sh 04_train.py --time-min 30")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if ckpt["config"]["vocab_size"] != tok.vocab_size:
        sys.exit(f"Модель из {ckpt_path} обучена с другим токенизатором: у неё словарь из "
                 f"{ckpt['config']['vocab_size']} токенов, у нынешнего — {tok.vocab_size}. Нужна модель, "
                 f"обученная на данных, которые сейчас лежат в data/processed.")
    if args.seed is not None:
        torch.manual_seed(args.seed)
    model = GPT(GPTConfig(**ckpt["config"])).to(device).eval()
    model.load_state_dict(ckpt["model"])

    ids = []  # всё написанное: затравка, ваши фразы и продолжения модели — модель читает это как один текст
    if args.prime_tokens:
        ids += prime(np.load(DATA_PROCESSED / "train.npy", mmap_mode="r"), args.prime_tokens)

    header("🤖 МОДЕЛЬ")
    print(f"   Чекпоинт: {ckpt_path} (обучена на шаге {ckpt['step']}, проверочный loss {ckpt['val_loss']:.3f})")
    print(f"   Устройство: {device} (архитектура {arch()}), температура {args.temperature}, top-k {args.top_k}")
    if args.repetition_penalty != 1.0:
        print(f"   Штраф повторов: {args.repetition_penalty}")
    print(f"   Скрытая затравка: {args.prime_tokens} токенов классики" if args.prime_tokens
          else "   Без затравки: первая фраза начинается с чистого листа")

    header("💬 РАЗГОВОР")
    print("   Модель не отвечает на вопросы, а дописывает текст за классиков.")
    print("   Пишите фразу как в книгах, например:  — Скажи мне,   или   Утро было морозное.")
    print("   Написанное остаётся в памяти модели: получается общий рассказ, а не отдельные вопросы и ответы.")
    print("   Пробел в конце не нужен. Пустая строка или «выход» — закончить.\n")
    on_screen = sys.stdout.isatty()  # вывод идёт на экран, а не в файл: тогда включаем цвет
    user_color, model_color, reset = ((USER_COLOR, MODEL_COLOR, RESET_COLOR) if on_screen else ("", "", ""))
    while True:
        try:
            prompt = input(f"{user_color}Вы> ").strip()  # набранную строку печатает терминал тем же цветом
        except (EOFError, KeyboardInterrupt):  # Ctrl-D или Ctrl-C
            print(reset)
            break
        print(reset, end="")  # после Enter возвращаем обычный цвет
        if prompt.lower() in EXIT_WORDS:
            break
        ids += tok.encode("\n\n" + prompt)  # новая фраза — новый абзац, как в книгах
        start = len(ids)
        ids = continue_text(model, ids, tok, device, args)
        print(f"{model_color}Модель> {tok.decode(ids[start:]).strip()}{reset}\n")


if __name__ == "__main__":
    main()
