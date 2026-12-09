Окружение
CPython 3.13.5, Linux x86_64, glibc 2.41.
Интерпретатор собран GCC 14.2.0; для запуска компилятор не требуется.
Готовые пакеты устанавливаются с PyPI; точные версии всех зависимостей
указаны в requirements.txt. Для LightGBM нужна libgomp.so.1
(в исходном окружении libgomp1 14.2.0-19).

Запуск
Распакуйте архив и поместите исходные train.csv и test.csv рядом
с solution.py. Выполните из этой папки:

python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
.venv/bin/python solution.py --train train.csv --test test.csv --output submission.csv --folds 5 --seed 2026 --threads 6 --artifacts-dir artifacts

Результат: submission.csv с колонкой campaign_success (0 или 1)
в порядке строк test.csv. Каталог artifacts содержит результаты
внутренней проверки и вероятности.

Вспомогательный код и сторонние зависимости
fill_missing.py — вспомогательный модуль решения, включённый в архив.
Сторонние библиотеки устанавливаются через pip; их исходники в архив
не включены. Источники пакетов из requirements.txt:
NumPy: https://github.com/numpy/numpy
pandas: https://github.com/pandas-dev/pandas
scikit-learn: https://github.com/scikit-learn/scikit-learn
LightGBM: https://github.com/lightgbm-org/LightGBM
SciPy: https://github.com/scipy/scipy
joblib: https://github.com/joblib/joblib
narwhals: https://github.com/narwhals-dev/narwhals
threadpoolctl: https://github.com/joblib/threadpoolctl
cloudpickle: https://github.com/cloudpipe/cloudpickle
python-dateutil: https://github.com/dateutil/dateutil
six: https://github.com/benjaminp/six
