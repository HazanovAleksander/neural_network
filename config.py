"""Общие настройки проекта: пути, источники текстов, пресеты модели, фразы для генерации."""

import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent  # папка проекта
DATA_RAW = ROOT / "data" / "raw"  # скачанные исходники (только здесь лежит скачанное)
DATA_PROCESSED = ROOT / "data" / "processed"  # очищенный текст, токенайзер, токены
OUT = ROOT / "out"  # чекпоинты, логи, примеры

# --- Источники текстов -------------------------------------------------------
AUTHORS = {  # короткое имя -> автор
    "pushkin": "А. С. Пушкин",
    "gogol": "Н. В. Гоголь",
    "lermontov": "М. Ю. Лермонтов",
    "goncharov": "И. А. Гончаров",
    "turgenev": "И. С. Тургенев",
    "dostoevsky": "Ф. М. Достоевский",
    "tolstoy": "Л. Н. Толстой",
    "chekhov": "А. П. Чехов",
    "leskov": "Н. С. Лесков",
    "saltykov": "М. Е. Салтыков-Щедрин",
    "ostrovsky": "А. Н. Островский",
    "kuprin": "А. И. Куприн",
    "bunin": "И. А. Бунин",
    "garshin": "В. М. Гаршин",
    "korolenko": "В. Г. Короленко",
    "herzen": "А. И. Герцен",
    "aksakov_st": "С. Т. Аксаков",
    "grigorovich": "Д. В. Григорович",
    "mamin_sibiryak": "Д. Н. Мамин-Сибиряк",
    "marko_vovchok": "Марко Вовчок",
    "potapenko": "И. Н. Потапенко",
    "zagoskin": "М. Н. Загоскин",
    "ertel": "А. И. Эртель",
    "reshetnikov": "Ф. М. Решетников",
    "pomyalovsky": "Н. Г. Помяловский",
    "sleptsov": "В. А. Слепцов",
    "boborykin": "П. Д. Боборыкин",
    "krestovsky": "В. В. Крестовский",
    "danilevsky": "Г. П. Данилевский",
    "uspensky_gleb": "Г. И. Успенский",
    "andreev": "Л. Н. Андреев",
    "averchenko": "А. Т. Аверченко",
    "tafffi": "Тэффи",
    "sologub": "Ф. К. Сологуб",
    "remizov": "А. М. Ремизов",
    "shmelev": "И. С. Шмелёв",
    "zaitsev": "Б. К. Зайцев",
    "veresaev": "В. В. Вересаев",
    "artsybashev": "М. П. Арцыбашев",
}
# Основной набор — Imperius/ru-classic на Hugging Face: лицензия CC0, тексты собраны с lib.ru,
# по одному файлу UTF-8 на автора. Пушкина в нём нет.
HF_BASE = "https://huggingface.co/datasets/Imperius/ru-classic/resolve/main/per_author"
HF_FILES = ["gogol", "lermontov", "goncharov", "turgenev", "dostoevsky", "tolstoy", "chekhov"]
HF_FILES += [
    "leskov", "saltykov", "ostrovsky", "kuprin", "bunin", "garshin", "korolenko", "herzen",
    "aksakov_st", "grigorovich", "mamin_sibiryak", "marko_vovchok", "potapenko", "zagoskin",
    "ertel", "reshetnikov", "pomyalovsky", "sleptsov", "boborykin", "krestovsky", "danilevsky",
    "uspensky_gleb", "andreev", "averchenko", "tafffi", "sologub", "remizov", "shmelev",
    "zaitsev", "veresaev", "artsybashev",
]
# Пушкин — с lib.ru. Файлы там лежат в разных кодировках (попадались KOI8-R и Windows-1251),
# поэтому кодировку определяем по содержимому.
LIBRU_BASE = "http://lib.ru/LITRA/PUSHKIN"
LIBRU_ENCODINGS = ("utf-8", "koi8-r", "cp1251")
LIBRU_FILES = {  # файл на lib.ru -> (что внутри, как склеивать строки)
    "p5.txt": ("Романы и повести", "prose"),
    "p4.txt": ("Евгений Онегин, Маленькие трагедии", "verse"),
}
PUSHKIN = "pushkin"

# Файл в data/raw -> (автор, как склеивать строки). Способы описаны в to_paragraphs() файла 03.
# Нужен и для того, чтобы откладывать на проверку конец текста каждого автора, а не случайные куски.
RAW_FILES = {
    **{f"{name}.txt": (name, "auto") for name in HF_FILES},  # в наборе проза вперемешку со стихами
    **{f"{PUSHKIN}_{f}": (PUSHKIN, kind) for f, (_, kind) in LIBRU_FILES.items()},
}

# --- Данные ------------------------------------------------------------------
VAL_FRACTION = 0.02  # какая доля текста каждого автора идёт на проверку (последние 2 %)
MAX_CHARS_PER_AUTHOR = 8_000_000  # сколько символов текста каждого автора берём (~16 МБ в UTF-8)

# --- Токенайзер --------------------------------------------------------------
NUM_MERGES = 2000  # сколько слияний учит BPE: словарь = алфавит + столько токенов
TOKENIZER_TRAIN_CHARS = 1_500_000  # на каком объёме текста обучаем токенайзер

# --- Пресеты модели ----------------------------------------------------------
# batch_size × grad_accum — сколько отрезков текста суммарно обрабатывается за один шаг.
PRESETS = {
    "cpu": dict(block_size=256, n_layer=4, n_head=6, n_embd=192, batch_size=32, grad_accum=1, lr=8e-4),
    "mps": dict(block_size=512, n_layer=6, n_head=6, n_embd=384, batch_size=16, grad_accum=4, lr=6e-4),
    "20m": dict(block_size=512, n_layer=6, n_head=8, n_embd=512, batch_size=8, grad_accum=8, lr=4e-4),
}
DROPOUT = 0.1  # доля нейронов, случайно выключаемых на шаге обучения (защита от заучивания)
BETAS = (0.9, 0.95)  # параметры AdamW
WEIGHT_DECAY = 0.1  # слабое «удержание» весов около нуля (тоже защита от заучивания)
GRAD_CLIP = 1.0  # не даём градиенту стать слишком большим
WARMUP_FRAC = 0.02  # на какой доле шагов скорость обучения плавно вырастает от нуля
MIN_LR_FRAC = 0.1  # до какой доли стартовой скорости обучения опускаемся к концу

# --- Генерация ---------------------------------------------------------------
PROMPTS = [  # начала фраз, которые модель будет продолжать (пунктуация — как в корпусе после шага 3)
    "— Скажи мне, ",
    "Князь ",
    "Наташа ",
    "Утро было морозное. ",
    "— Вы сейчас куда? — ",
    "Он вышел на улицу и ",
]


def header(title):
    """Печатает заголовок этапа — чтобы вывод скрипта было удобно читать."""
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


def interpreter():
    """Чем запускать следующие скрипты: тот же Python, которым запущен этот.
    Окружение у каждой машины своё, поэтому путь берётся из запуска, а не из README."""
    try:
        return str(Path(sys.executable).relative_to(ROOT))
    except ValueError:
        return sys.executable


def arch():
    """Архитектура, под которую собран запущенный Python: «arm64» или «x86_64» (оно же amd64).
    arm64 — родной режим Apple Silicon: PyTorch видит встроенный GPU (MPS);
    x86_64 — Python работает через Rosetta или на Intel Mac: встроенный GPU он не видит,
    и даже если torch импортируется, обучение пойдёт на процессоре."""
    return platform.machine()
