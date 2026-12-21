"""Шаг 2. Скачиваем тексты в data/raw/.

Основные авторы — из набора Imperius/ru-classic на Hugging Face (по файлу на автора, UTF-8).
Пушкин — с lib.ru (текст обёрнут в HTML, кодировка у файлов разная). Уже скачанные файлы пропускаются.
Запуск:  .venv/bin/python -I 02_download_data.py
"""

import html as html_lib
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # чтобы видеть config.py при запуске с -I

import requests

from config import (AUTHORS, DATA_RAW, HF_BASE, HF_FILES, LIBRU_BASE, LIBRU_ENCODINGS, LIBRU_FILES, PUSHKIN,
                    header)

USER_AGENT = "educational-llm-project/1.0 (personal study; one file per author)"  # только латиница: так требует HTTP
TAG_RE = re.compile(r"<[^>]+>")  # любой HTML-тег
COMMON_LETTERS = set("оеаинтсрвл")  # самые частые русские буквы — по ним узнаём правильную кодировку


def fetch(url):
    r = requests.get(url, stream=True, timeout=(10, 120), headers={"User-Agent": USER_AGENT})
    r.raise_for_status()
    return r


def download_file(url, dest):
    """Качает файл на диск по частям. Возвращает (байт, секунд)."""
    t0 = time.time()
    part = dest.with_suffix(dest.suffix + ".part")  # качаем во временный файл, чтобы не остался недокачанный
    with fetch(url) as r, open(part, "wb") as f:
        encoded = bool(r.headers.get("Content-Encoding"))
        expected = int(r.headers.get("Content-Length") or 0)
        for chunk in r.iter_content(chunk_size=1 << 20):
            f.write(chunk)
    size = part.stat().st_size
    if expected and not encoded and size != expected:
        part.unlink()
        raise IOError(f"{dest.name}: скачалось {size} байт, а должно быть {expected}")
    part.replace(dest)
    return size, time.time() - t0


def decode_russian(raw):
    """lib.ru хранит файлы в разных кодировках. Перебираем варианты и берём тот,
    где доля самых частых русских букв наибольшая — в неправильной кодировке буквы перемешаны."""
    best_text, best_encoding, best_score = None, None, -1.0
    for encoding in LIBRU_ENCODINGS:
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        letters = [c.lower() for c in text if c.isalpha()]
        score = sum(c in COMMON_LETTERS for c in letters) / max(len(letters), 1)
        print(f"      {encoding}: {score:.0%} частых русских букв")
        if score > best_score:
            best_text, best_encoding, best_score = text, encoding, score
    if best_text is None:
        raise ValueError("не удалось распознать кодировку файла")
    return best_text, best_encoding


def extract_libru_text(raw):
    """Достаёт текст из страницы lib.ru: убирает служебную обёртку и все HTML-теги."""
    page, encoding = decode_russian(raw)
    text = page.split("</form></div>", 1)[-1]  # верхняя панель выбора формата
    text = re.split(r"<pre><hr noshade>|</body>", text, maxsplit=1)[0]  # нижний колонтитул
    text = html_lib.unescape(TAG_RE.sub("", text))  # &nbsp; и другие коды -> настоящие символы
    return text.strip() + "\n", encoding


def download_libru(url, dest):
    t0 = time.time()
    with fetch(url) as r:
        text, _ = extract_libru_text(r.content)
    dest.write_text(text, encoding="utf-8")
    return len(text.encode("utf-8")), time.time() - t0


def main():
    DATA_RAW.mkdir(parents=True, exist_ok=True)
    header("⬇️ СКАЧИВАЕМ ТЕКСТЫ")

    print(f"\n1️⃣ {AUTHORS[PUSHKIN]} — lib.ru")
    for name, (title, _) in LIBRU_FILES.items():
        dest = DATA_RAW / f"{PUSHKIN}_{name}"
        if dest.exists():
            print(f"   {title}: уже скачано")
            continue
        time.sleep(3.5)  # lib.ru просит делать запросы не чаще, чем раз в 3 секунды (robots.txt)
        size, sec = download_libru(f"{LIBRU_BASE}/{name}", dest)
        print(f"   {title}: {size / 1e3:.0f} КБ за {sec:.1f} с")

    print("\n2️⃣ Остальные авторы — Hugging Face, набор Imperius/ru-classic")
    for short in HF_FILES:
        dest = DATA_RAW / f"{short}.txt"
        if dest.exists():
            print(f"   {AUTHORS[short]}: уже скачано")
            continue
        size, sec = download_file(f"{HF_BASE}/{short}.txt", dest)
        print(f"   {AUTHORS[short]}: {size / 1e6:.1f} МБ за {sec:.0f} с ({size / 1e6 / max(sec, 0.1):.1f} МБ/с)")

    header("📦 ЧТО В ПАПКЕ data/raw")
    files = [f for f in sorted(DATA_RAW.iterdir()) if f.is_file()]
    for f in files:
        print(f"   {f.name:<22} {f.stat().st_size / 1e6:>7.1f} МБ")
    print(f"   {'Итого':<22} {sum(f.stat().st_size for f in files) / 1e6:>7.1f} МБ")


if __name__ == "__main__":
    main()
