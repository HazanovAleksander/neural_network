#!/usr/bin/env bash
# Запускает скрипт проекта тем окружением, которое работает на этой машине.
#
# Окружение привязано к машине, где его создали (.venv — основной компьютер, .venv-vm — виртуальная
# машина), поэтому на другой машине ярлык python есть, а запускать нечего. Перебираем все окружения
# и берём первое, где Python запускается и видит PyTorch. Тогда команда одна и та же на обеих машинах.
#
# Запуск:  bash run.sh 06_chat.py
#          bash run.sh 04_train.py --time-min 30
# Имя скрипта — первый аргумент, дальше идут его параметры. Вызов из любой папки: пути в параметрах
# считаются от папки проекта.

cd "$(dirname "$0")" || exit 1

script="${1:-}"
if [ -z "$script" ] || [ ! -f "$script" ]; then
    echo "Укажите скрипт проекта, например:  bash run.sh 06_chat.py"
    exit 1
fi
shift

for dir in .venv .venv-*; do
    [ -x "$dir/bin/python" ] || continue  # битый ярлык -x не проходит
    if "$dir/bin/python" -I -c "import torch" >/dev/null 2>&1; then
        exec "$dir/bin/python" -I "$script" "$@"
    fi
done

echo "Ни одно окружение (.venv, .venv-*) не запускается на этой машине: они созданы на других машинах."
echo "Создайте здесь своё и повторите команду:"
echo "  python3.14 -m venv .venv-notebook"
echo "  .venv-notebook/bin/python -m pip install -r requirements.txt"
exit 1
