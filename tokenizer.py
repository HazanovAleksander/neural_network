"""BPE-токенайзер, написанный с нуля — без внешних библиотек.

Нейросеть не читает буквы: она понимает только номера токенов.
BPE (Byte Pair Encoding) начинает с того, что каждый символ — отдельный токен,
и много раз повторяет один шаг: найти самую частую пару соседних токенов
и слить её в новый токен. Так из символов вырастают частые куски слов:
"пр", "что", "ость", " при"...
"""

import json
import re
from collections import Counter
from pathlib import Path

UNK = "<unk>"  # вместо символа, которого не было в обучающем тексте (его номер — 0)

# 1. Текст режется на «слова»: буквы, числа, знаки, переводы строки.
#    Пробел перед словом приклеивается к слову — так же сделано в GPT.
PRETOKEN_RE = re.compile(
    r" ?[^\W\d_]+"       # слово из букв (с необязательным пробелом впереди)
    r"| ?\d+"            # число
    r"| ?(?:[^\s\w]|_)"  # один знак препинания или другой символ
    r"|\n+"              # перевод строки: один — новая строка, два — новый абзац
    r"|[^\S\n]+"         # остальные пробелы (без захвата переводов строки)
)


def merge_word(word, pair, new_token):
    """Сливает все вхождения пары внутри одного слова: ["п","р","и"] + ("п","р") -> ["пр","и"]."""
    a, b = pair
    out, i = [], 0
    while i < len(word):
        if i + 1 < len(word) and word[i] == a and word[i + 1] == b:
            out.append(new_token)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out


class BPETokenizer:
    def __init__(self, alphabet, merges):
        self.alphabet = list(alphabet)
        self.merges = [tuple(p) for p in merges]  # порядок слияний: чем раньше, тем важнее
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        # Словарь: <unk>, исходные символы, затем все слияния по порядку
        self.vocab = [UNK] + self.alphabet + [a + b for a, b in self.merges]
        self.stoi = {t: i for i, t in enumerate(self.vocab)}  # токен -> номер
        self.itos = {i: t for i, t in enumerate(self.vocab)}  # номер -> токен
        self._cache = {}  # уже разбитые слова: одно слово встречается в тексте тысячи раз

    @property
    def vocab_size(self):
        return len(self.vocab)

    @classmethod
    def train(cls, text, num_merges, alphabet_text=None):
        """Учит слияния на тексте.

        alphabet_text — если передан, исходный алфавит берётся из него: например, из всего
        обучающего текста, а не только из куска, на котором учится токенайзер.
        """
        word_counts = Counter(PRETOKEN_RE.findall(text))
        words = [[*w] for w in word_counts]  # каждое отличающееся слово — список токенов
        freqs = list(word_counts.values())
        alphabet = sorted(set(alphabet_text if alphabet_text is not None else text))
        merges = []
        for _ in range(num_merges):
            # 2. Считаем пары соседних токенов — с учётом того, сколько раз встречается слово
            pairs = Counter()
            for word, freq in zip(words, freqs):
                for pair in zip(word, word[1:]):
                    pairs[pair] += freq
            if not pairs:
                break
            # 3. Самую частую пару сливаем — сразу во всех словах
            best = max(pairs, key=pairs.get)
            merges.append(best)
            words = [merge_word(w, best, best[0] + best[1]) for w in words]
        return cls(alphabet, merges)

    def _split_word(self, word):
        """Разбирает слово на токены: раз за разом сливаем ту пару, что была выучена раньше остальных."""
        toks = list(word)
        while len(toks) > 1:
            pairs = set(zip(toks, toks[1:]))
            best = min(pairs, key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            toks = merge_word(toks, best, best[0] + best[1])
        return toks

    def tokenize(self, text):
        """Текст -> список токенов-строк."""
        out = []
        for word in PRETOKEN_RE.findall(text):
            if word not in self._cache:
                self._cache[word] = self._split_word(word)
            out.extend(self._cache[word])
        return out

    def encode(self, text):
        """Текст -> список номеров токенов."""
        return [self.stoi.get(t, 0) for t in self.tokenize(text)]

    def decode(self, ids):
        """Номера токенов -> текст."""
        return "".join(self.itos[int(i)] for i in ids)

    def save(self, path):
        data = {"alphabet": self.alphabet, "merges": [list(p) for p in self.merges]}
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["alphabet"], data["merges"])
