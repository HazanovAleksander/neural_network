"""Шаг 3. Готовим тексты к обучению.

 1) Чистим: убираем служебные строки и отступы, склеиваем фразы, разорванные переносом по строкам,
    приводим знаки препинания к одному написанию (тире — «—», многоточие — три точки).
 2) Делим: у каждого автора последние 2 % текста откладываем на проверку — модель их никогда не увидит.
 3) Обучаем токенайзер BPE (см. tokenizer.py) и превращаем текст в номера токенов.
Запуск:  .venv/bin/python -I 03_prepare_data.py
"""

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # чтобы видеть config.py и tokenizer.py при запуске с -I

import numpy as np

from config import (AUTHORS, DATA_PROCESSED, DATA_RAW, MAX_CHARS_PER_AUTHOR, NUM_MERGES, RAW_FILES,
                    TOKENIZER_TRAIN_CHARS, VAL_FRACTION, header, interpreter)
from tokenizer import BPETokenizer

FOOTNOTE_RE = re.compile(r"\{\d+\}")  # маркеры сносок вида {12}
JUNK_LINE_RE = re.compile(
    r"""^(                                 # пробелы в шаблоне не работают: вместо них — \s
         (?::|":?)                                 # служебные огрызки ": и : в начале файлов набора
       | Обзоры
       | OCR\b.*
       | Доп\.?\s*правка.*
       | Last-modified.*
       | .*Библиотека\s+поэта.*
       | Версия\s+\d+\.\d+\s+от.*                # выходные данные в файлах lib.ru
       | Оригинал:.*
       | .*Собрание\s+сочинений.*:.*\b(1[89]|20)\d\d\b.*
       | .*(Издани[ея]|здательств\w*|Гослитиздат).*\b(1[89]|20)\d\d\b.*  # выходные данные издания
       | https?://\S+
       | \d{1,4}                                 # строка из одних цифр: номера глав и строк, годы
        | [-–—]+                                   # линия из одних дефисов или тире — разделитель
        | [-._*=#]{3,}                            # прочие линии-разделители
    )\s*$""", re.VERBOSE)
NAME_LINE_RE = re.compile(r"^[А-ЯЁ][а-яё]+ [А-ЯЁ][а-яё]+ [А-ЯЁ][а-яё]+$")  # «Гоголь Николай Васильевич»
# Файл в наборе — это склеенные документы, и каждый начинается с имени автора и названия.
# Документы с такими названиями — не литература, а списки изданий, служебные записи, варианты
# и черновые редакции; пропускаем их целиком.
SKIP_TITLE_RE = re.compile(r"биобиблиографическая справка|^Библиография"
                           r"|^Рапорт |^Запись в журнале заседаний|^Доклад о|^Отзыв о"
                           r"|вариант|редакци|автограф|подготовительные материалы|наброск"
                           r"|^Обзоры|^Альбомные|оглавление|воспоминания[хм]? современников",
                           re.IGNORECASE)

# Научный аппарат собраний сочинений (варианты, разночтения, комментарии с номерами страниц)
# рассыпан по файлам вперемешку с литературой, и заголовков у него нет — только характерные
# маркеры. Маркеры сравниваются с началом любой строки абзаца: аппарат часто прилипает к живому
# тексту снаружи (цитата + «Стр. 145.» в конце) и оказывается внутри одного абзаца. Заучив эти
# ряды, модель отвечала поддельной библиографией и опечатками (см. README). В живой прозе строка
# не начинается со ссылки на страницу, а «Вместо» с двоеточием — только редакторское разночтение
# («Вместо ответа он...» — без двоеточия).
APPARATUS_MARK = re.compile(
    r"^ *[Сс]тр\. *(?:\d|[А-ЯЁ]{1,2}\.|[Сс]тр\.|из )"  # «Стр. 145.», «Стр. ПО.», «Стр. стр. 45», «Стр. из ИМ»
    r"|^[Вв]место: *$"                                  # «Вместо:» — начало разночтения
    r"|[вВ] изд\.|[иИ]зд\. ?\d+ г\."                    # сравнение изданий: «в изд. 73 г.:»
    r"|^\(взято по"                                     # «(взято по I изд. 68 г.)» — откуда взят вариант
    r"|^[Чч]\. *[IVX]+, *гл\."                          # «Ч. I, гл. I.» — где в томе разночтение
    r"|^[Оо]печатка\.? *$"                              # помета «Опечатка.»
    r"|^[Пп]ечата(?:ется|но) по ",                      # «Печатается по автографу...»
    re.MULTILINE | re.IGNORECASE)
VARIANT_HEAD_RE = re.compile(r"[Вв]место: *")  # за «Вместо:» всегда идёт сам обрывок разночтения


def drop_apparatus(paragraphs):
    """Выбрасывает абзацы научного аппарата изданий. Единственное исключение — абзац сразу
    после «Вместо:»: это само разночтение-обрывок, по одному от реплики его не отличить."""
    out, take_next = [], False
    for p in paragraphs:
        if APPARATUS_MARK.search(p):
            take_next = bool(VARIANT_HEAD_RE.fullmatch(p))
            continue
        if take_next and len(p) < 200:
            take_next = False
            continue
        take_next = False
        out.append(p)
    return out
WORD_RE = re.compile(r"[^\W\d_]+")  # слово из букв
TERMINAL = ".!?…»\")"  # чем заканчивается законченная фраза
INVISIBLES = "\xad\u200b\u200e\u200f\ufeff"  # мягкий перенос, невидимые знаки, метка BOM
DASH_RE = re.compile(r"(?<!\S)[-–](?=\s)|-{2,}")  # тире: одиночный дефис/короткое тире у пробела или в начале строки, либо «--»
LONG_DOTS_RE = re.compile(r"\.{4,}")  # четыре точки и больше
TWO_DOTS_RE = re.compile(r"(?<![!?.])\.\.(?!\.)")  # ровно две точки — не «!..» и не «?..»
DOUBLED_MARK_RE = re.compile(r"([,;:!?])\1+")  # один и тот же знак подряд: ",,", "!!", "??"
DEMO = "Мой дядя самых честных правил, когда не в шутку занемог, она уважать себя заставила"


def normalize_chars(text):
    """Убирает управляющие и невидимые символы, неразрывные пробелы превращает в обычные."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    for c in INVISIBLES:
        text = text.replace(c, "")
    return "".join(c for c in text if c in "\n\t" or (ord(c) >= 32 and not 0x7F <= ord(c) <= 0x9F))


def tidy_punctuation(paragraph):
    """Приводит знаки препинания к одному написанию.

    - Тире — всегда «—». В исходниках оно записано двумя дефисами («--») или одним («- сказал он»).
    - Многоточие — три точки: две точки и серии из четырёх и больше сокращаются. «!..» и «?..» —
      обычное для классики написание — остаются.
    - Повторённый знак (",,", "!!", "??") остаётся один раз.
    Дефисы внутри слов («кто-то») и между цифрами («35-68») не трогаются."""
    for pattern, replacement in ((DASH_RE, "—"), (LONG_DOTS_RE, "..."), (TWO_DOTS_RE, "..."),
                                 (DOUBLED_MARK_RE, r"\1")):
        paragraph = pattern.sub(replacement, paragraph)
    return paragraph


def joins_line(prev, line, gap):
    """Нужно ли приклеить line к предыдущей строке prev как продолжение фразы, разорванной
    переносом текста по ширине строки. gap — была ли между ними пустая строка."""
    long_prev = len(prev) >= 50
    if gap:  # после пустой строки новый абзац со строчной буквы не начинается — значит, фраза разорвана
        return long_prev and line[:1].islower()
    return (long_prev and len(line) >= 50  # две длинные строки подряд — почти наверняка проза
            or long_prev and prev[-1] not in TERMINAL and line[:1].islower())  # либо фраза оборвана на середине


def to_paragraphs(text, mode):
    """Текст -> список абзацев. В исходниках абзацы отделены пустыми строками, строки стихов — одиночными.

    mode — что делать со строками:
      "auto"  — склеивать только разорванные посреди фразы (в наборе проза вперемешку со стихами);
      "prose" — склеивать все строки внутри абзаца (в прозаических файлах lib.ru так перенесён каждый абзац);
      "verse" — не склеивать ничего, каждая строка стиха остаётся отдельной.
    """
    lines, gap_before = [], []
    gap = True  # была ли пустая строка перед текущей (начало текста тоже считаем разрывом)
    for raw in text.split("\n"):
        line = FOOTNOTE_RE.sub("", " ".join(raw.split()))  # отступы и лишние пробелы — долой
        if JUNK_LINE_RE.match(line):
            continue  # служебную строку просто выбрасываем
        if not line:
            gap = True
        else:
            lines.append(line)
            gap_before.append(gap)
            gap = False

    paragraphs = []  # каждый абзац или стихотворение — список строк
    for line, gap in zip(lines, gap_before):
        prev = paragraphs[-1] if paragraphs else None
        if prev is not None and (mode == "prose" and not gap
                                 or mode == "auto" and joins_line(prev[-1], line, gap)):
            prev[-1] += " " + line  # продолжение разорванной фразы
        elif prev is not None and not gap:
            prev.append(line)  # следующая строка того же абзаца
        else:
            paragraphs.append([line])  # новый абзац
    return ["\n".join(p) for p in paragraphs]


def drop_nonliterary(text):
    """Выбрасывает документы с нелитературным заголовком: от строки с именем автора
    и до следующей такой строки."""
    lines = text.split("\n")
    out, skipping = [], False
    for i, line in enumerate(lines):
        if NAME_LINE_RE.match(line.strip()):
            title = next((l.strip() for l in lines[i + 1:i + 4] if l.strip()), "")
            skipping = bool(SKIP_TITLE_RE.search(title))
        if not skipping:
            out.append(line)
    return "\n".join(out)


def cap_author_text(text):
    """Берём не больше MAX_CHARS_PER_AUTHOR символов; границу ставим на разрыве абзаца."""
    end = text.find("\n\n", MAX_CHARS_PER_AUTHOR)
    return text if end == -1 else text[:end]


def split_train_val(text):
    """Последние VAL_FRACTION текста — на проверку. Границу ставим на разрыве абзаца."""
    target = len(text) - int(len(text) * VAL_FRACTION)
    cut = text.rfind("\n\n", 0, target)
    if cut <= 0:
        return text[:target], text[target:]
    return text[:cut], text[cut + 2:]


def sample_text(text, total_chars):
    """Равномерная «выборка» из всего текста: кусочки через равные промежутки,
    чтобы обучению токенайзера достались все авторы."""
    chunk = 20_000
    step = max(1, len(text) // max(1, total_chars // chunk))
    return "".join(text[i:i + chunk] for i in range(0, len(text), step))


def main():
    DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    header("🧹 ЧИСТКА ТЕКСТА")
    by_author = {}  # автор -> список очищенных кусков
    for fname, (author, mode) in RAW_FILES.items():
        raw = (DATA_RAW / fname).read_text(encoding="utf-8")
        if mode == "auto":
            raw = drop_nonliterary(raw)
        # Знаки препинания приводим к одному виду после чистки строк: линию из дефисов должен увидеть
        # to_paragraphs и выбросить целиком, а не превратить её в одинокое тире.
        paragraphs = [tidy_punctuation(p) for p in to_paragraphs(normalize_chars(raw), mode)]
        paragraphs = drop_apparatus(paragraphs)  # научный аппарат изданий — тоже не литература
        head, tail = paragraphs[:6], paragraphs[6:]  # набор начинает файл именем автора — убираем его
        paragraphs = [p for p in head if not NAME_LINE_RE.match(p)] + tail
        by_author.setdefault(author, []).append("\n\n".join(paragraphs))
        print(f"   {fname:<18} {len(raw) / 1e6:5.1f} -> {sum(map(len, paragraphs)) / 1e6:5.1f} млн символов, "
              f"{len(paragraphs):>7} абзацев")

    header("✂️ ОБУЧЕНИЕ И ПРОВЕРКА")
    train_parts, val_parts = [], []
    for author, parts in by_author.items():
        train, val = split_train_val(cap_author_text("\n\n".join(parts)))
        train_parts.append(train)
        val_parts.append(val)
        print(f"   {AUTHORS[author]:<20} обучение {len(train) / 1e6:5.1f} млн символов | "
              f"проверка {len(val) / 1e3:6.0f} тыс.")
    train_text, val_text = "\n\n".join(train_parts), "\n\n".join(val_parts)
    (DATA_PROCESSED / "train.txt").write_text(train_text, encoding="utf-8")
    (DATA_PROCESSED / "val.txt").write_text(val_text, encoding="utf-8")

    header("🔤 ОБУЧЕНИЕ ТОКЕНИЗАТОРА BPE")
    t0 = time.time()
    tok = BPETokenizer.train(sample_text(train_text, TOKENIZER_TRAIN_CHARS), NUM_MERGES, alphabet_text=train_text)
    print(f"   Обучался {time.time() - t0:.0f} с: {len(tok.merges)} слияний, алфавит {len(tok.alphabet)} символов, "
          f"словарь {tok.vocab_size} токенов")
    print("   Первые слияния: " + ", ".join((a + b).replace("\n", "⏎") for a, b in tok.merges[:25]))
    tok.save(DATA_PROCESSED / "tokenizer.json")
    pieces = tok.tokenize(DEMO)
    print(f"\n   «{DEMO}»")
    print(f"   {len(pieces)} токенов: " + " | ".join(pieces))

    header("🔢 ТЕКСТ -> НОМЕРА ТОКЕНОВ")
    t0 = time.time()
    counts = {}
    for split, text in (("train", train_text), ("val", val_text)):
        ids = np.array(tok.encode(text), dtype=np.int32)
        np.save(DATA_PROCESSED / f"{split}.npy", ids)
        counts[split] = (len(ids), len(text), len(WORD_RE.findall(text)))
        print(f"   {split:<5} {len(ids) / 1e6:5.2f} млн токенов | {len(text) / 1e6:5.1f} млн символов | "
              f"{counts[split][2] / 1e6:4.2f} млн слов")
    (DATA_PROCESSED / "meta.json").write_text(json.dumps({
        "vocab_size": tok.vocab_size,
        "train_tokens": counts["train"][0],
        "val_tokens": counts["val"][0],
    }), encoding="utf-8")

    n_tok, n_char, n_word = counts["train"]
    print(f"\n   Токенизация заняла {time.time() - t0:.0f} с")
    print(f"   На одно слово выходит {n_tok / n_word:.2f} токена, на один токен {n_char / n_tok:.1f} символа")
    print(f"   Дальше:  {interpreter()} -I 04_train.py --smoke")


if __name__ == "__main__":
    main()
