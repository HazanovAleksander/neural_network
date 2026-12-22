"""Шаг 1. Смотрим, на чём будем обучать.

Печатает версии, процессор, память, есть ли GPU (MPS), и замеряет скорость обучения
на каждом доступном устройстве — чтобы понять, сколько успеем за отведённое время.
Запуск:  .venv/bin/python -I 01_check_env.py
"""

import os
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # чтобы видеть config.py и model.py при запуске с -I

import torch

from config import PRESETS, arch, header, interpreter
from model import GPT, GPTConfig, num_parameters

VOCAB = 1200  # приблизительный размер словаря: для замера скорости этого достаточно
WARMUP_STEPS, MEASURE_STEPS = 3, 6


def cpu_name():
    try:
        out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                             capture_output=True, text=True, timeout=5)
        return out.stdout.strip() or platform.processor()
    except (OSError, subprocess.SubprocessError):
        return platform.processor()


def ram_gb():
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024 ** 3
    except (OSError, ValueError, AttributeError):
        return None


def make_model(preset):
    p = PRESETS[preset]
    return GPT(GPTConfig(VOCAB, p["block_size"], p["n_layer"], p["n_head"], p["n_embd"]))


def bench(device, preset):
    """Скорость обучения на устройстве. Возвращает (токенов в секунду, секунд на шаг)."""
    p = PRESETS[preset]
    torch.manual_seed(0)
    model = make_model(preset).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    idx = torch.randint(0, VOCAB, (p["batch_size"], p["block_size"] + 1), device=device)
    x, y = idx[:, :-1], idx[:, 1:]

    def step():
        opt.zero_grad(set_to_none=True)
        for _ in range(p["grad_accum"]):
            (model.loss(x, y) / p["grad_accum"]).backward()
        opt.step()

    def sync():  # GPU работает асинхронно: ждём, пока он правда закончит
        if device == "mps":
            torch.mps.synchronize()

    for _ in range(WARMUP_STEPS):  # первые шаги медленнее — GPU компилирует программы
        step()
    sync()
    t0 = time.time()
    for _ in range(MEASURE_STEPS):
        step()
    sync()
    sec = (time.time() - t0) / MEASURE_STEPS
    return p["batch_size"] * p["block_size"] * p["grad_accum"] / sec, sec


def check_mps_matches_cpu(preset):
    """Страховка для GPU: оценки одной и той же модели на одних и тех же данных должны совпасть
    на процессоре и на MPS. Возвращает самое большое расхождение.

    Смещениям задаём случайные значения, а не нули, и сравниваем оценки, а не loss: так проверка
    замечает и неверную маску внимания, и слой, который не прибавляет смещение. На случайной модели
    с нулевыми смещениями обе ошибки незаметны — так первая версия проверки пропустила вторую (см. README)."""
    p = PRESETS[preset]
    torch.manual_seed(42)
    model = make_model(preset).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(".bias"):
                param.normal_(0.0, 0.1)
    idx = torch.randint(0, VOCAB, (2, min(p["block_size"], 128)))
    with torch.no_grad():
        on_cpu = model(idx).cpu()
        on_mps = model.to("mps")(idx.to("mps")).cpu()
    return (on_cpu - on_mps).abs().max().item()


def main():
    mps = torch.backends.mps.is_available()
    devices = ["cpu"] + (["mps"] if mps else [])

    header("🖥 ОКРУЖЕНИЕ")
    ram = ram_gb()
    print(f"   Python     {platform.python_version()}")
    print(f"   PyTorch    {torch.__version__}")
    print(f"   Процессор  {cpu_name()}, ядер: {os.cpu_count()}, потоков в torch: {torch.get_num_threads()}")
    a = arch()
    print(f"   Архитектура {a} — " + ("родной Apple Silicon: встроенный GPU доступен PyTorch" if a == "arm64"
                                     else "Rosetta или Intel Mac: встроенный GPU недоступен, будет процессор"))
    print(f"   Память     {ram:.0f} ГБ" if ram else "   Память     узнать не удалось")
    os_label, os_ver = ("macOS", platform.mac_ver()[0]) if sys.platform == "darwin" else ("Система", platform.platform())
    print(f"   {os_label:<10} {os_ver}")
    print(f"   GPU (MPS)  {'доступен' if mps else 'недоступен — обучаемся на процессоре'}")

    header("🧮 СКОРОСТЬ ОБУЧЕНИЯ")
    speed = {}
    for device in devices:
        for preset in PRESETS:
            tok_per_sec, sec_per_step = bench(device, preset)
            speed[device, preset] = tok_per_sec
            print(f"   пресет {preset:>3} на {device:<3}  {tok_per_sec:>8,.0f} токенов/с "
                  f"(шаг за {sec_per_step:.2f} с)")

    if mps:
        header("✅ СВЕРКА GPU С ПРОЦЕССОРОМ")
        diff = check_mps_matches_cpu("mps")
        print(f"   Самое большое расхождение оценок модели на процессоре и на GPU: {diff:.1e}")
        print("   GPU считает модель правильно" if diff < 1e-3
              else "   ⚠️ расхождение велико — надёжнее обучать на процессоре")

    header("👉 ЧТО ДАЛЬШЕ")
    device = "mps" if mps else "cpu"
    preset = device if device in PRESETS else next(iter(PRESETS))
    print(f"   Модель пресета {preset}: {num_parameters(make_model(preset)) / 1e6:.1f} млн параметров")
    print(f"   За 30 минут она обработает примерно {speed[device, preset] * 1800 / 1e6:.1f} млн токенов")
    print(f"   Запуск обучения:  {interpreter()} -I 04_train.py --preset {preset} --time-min 30")


if __name__ == "__main__":
    main()
