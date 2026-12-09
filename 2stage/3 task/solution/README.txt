Прогноз урожайности сельхозкультуры

Запуск на Linux x86_64
Выполните команды из каталога задачи, где лежат исходные train.csv
и test.csv, а код находится в папке solution.

python3.13 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r solution/requirements.txt
.venv/bin/python solution/solution.py

Окружение
CPython 3.13.5, Linux x86_64, glibc 2.41.
Интерпретатор собран GCC 14.2.0. Для запуска достаточно интерпретатора
и готовых пакетов. Версии библиотек перечислены в requirements.txt.

Результат
Скрипт обучает ансамбль на всех строках train.csv и записывает
submission.csv рядом с ним. Единственный столбец yield_t_ha содержит
неотрицательные прогнозы в порядке строк test.csv. Для сдачи загрузите
CSV в тестирующую систему, выбрав компилятор (make) yandexdataschool.

Ансамбль объединяет CatBoost с попарными признаками и координатами из
квадратичной модели, взвешенную полиномиальную Ridge и ядерную Ridge.
Один из вариантов CatBoost обучается на квадратном корне урожайности.
Прогнозы усредняются в шкале log1p с поправкой на сжатие оценок.

Флаг --validate включает сравнение с предыдущим решением по RMSLE и
S = 100 * (1 - ln(1 + RMSLE)) на пяти фолдах KFold с перемешиванием
и random_state=42. Флаги --train, --test и
--output задают пути к таблицам.

На этих пяти фолдах RMSLE уменьшилась с 0,194546 до 0,190014.
Оценка S выросла с 82,2234 до 82,6035.

На трёх дополнительных разбиениях 80:20 с random_state 103, 271
и 611 ансамбль улучшил RMSLE на каждом разбиении. Объединённая RMSLE
уменьшилась с 0,18717 до 0,18291.

SHA-256 файла submission.csv
c25e0a3a80e1b687ffa09ee33fdec8141567400291cac65a8a4428d8eb395064

Вариант с TabICLv2

Усиленный ансамбль использует официальный открытый предобученный
чекпойнт TabICL. Для прогнозирования каждой строки модель использует
размеченные записи train.csv в качестве контекста. Выполнение локальное
на CPU. Скрипт записывает submission_tabicl.csv с одним столбцом yield_t_ha.

Установите пакеты из requirements.txt по инструкции выше и выполните

.venv/bin/python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install tabicl==2.2.0
curl -fL -o tabicl-regressor-v2-20260212.ckpt https://huggingface.co/jingang/TabICL/resolve/main/tabicl-regressor-v2-20260212.ckpt
.venv/bin/python solution/solution.py --tabicl-checkpoint tabicl-regressor-v2-20260212.ckpt

SHA-256 файла весов
0db9cb538f114e79026bf08f45f41ad8dd7ad2de2aaca9a5ca8cd3bd9748ae7a

Ансамбль усредняет прогнозы в шкале log1p с весами 0,40 для исходных
признаков, 0,35 для модели с поправкой на экстремальные значения и 0,25
для исходных и расчётных признаков. Поправка меняет масштаб цели в
зависимости от суммарного отклонения числовых признаков от медиан
обучающего фолда.

Для сравнения с предыдущим ансамблем на пяти фолдах добавьте --validate
к команде с --tabicl-checkpoint.

На тех же пяти фолдах RMSLE уменьшилась с 0,190014 до 0,172210,
а S выросла с 82,6035 до 84,1109. На трёх дополнительных разбиениях
80:20 с random_state 103, 271 и 611 объединённая RMSLE уменьшилась
с 0,182913 до 0,163984.

SHA-256 файла submission_tabicl.csv
1b83569498d603cf59a4d0e9d66930b55608ab283f9ea6013f192481c2b1688b

TabICL — https://github.com/soda-inria/tabicl
Чекпойнт — https://huggingface.co/jingang/TabICL/blob/main/tabicl-regressor-v2-20260212.ckpt

Источники
Формат входных данных и столбца ответа взят из комплекта задачи
«Прогноз урожайности сельхозкультуры» (baseline_solution.ipynb).
Сторонние реализации алгоритмов подключаются как пакеты из PyPI.
Официальные репозитории основных библиотек приведены ниже.

CatBoost — https://github.com/catboost/catboost
scikit-learn — https://github.com/scikit-learn/scikit-learn
NumPy — https://github.com/numpy/numpy
pandas — https://github.com/pandas-dev/pandas
SciPy — https://github.com/scipy/scipy

Версии и публичные страницы всех используемых пакетов
https://pypi.org/project/catboost/1.2.10/
https://pypi.org/project/cloudpickle/3.1.3/
https://pypi.org/project/contourpy/1.4.0/
https://pypi.org/project/cycler/0.12.1/
https://pypi.org/project/fonttools/4.69.1/
https://pypi.org/project/graphviz/0.21/
https://pypi.org/project/joblib/1.6.0/
https://pypi.org/project/kiwisolver/1.5.1/
https://pypi.org/project/matplotlib/3.11.2/
https://pypi.org/project/narwhals/2.29.0/
https://pypi.org/project/numpy/2.5.5/
https://pypi.org/project/packaging/26.4/
https://pypi.org/project/pandas/3.1.1/
https://pypi.org/project/pillow/13.0.0/
https://pypi.org/project/plotly/7.2.0/
https://pypi.org/project/pyparsing/3.3.3/
https://pypi.org/project/python-dateutil/4.0.0/
https://pypi.org/project/scikit-learn/1.9.1/
https://pypi.org/project/scipy/1.18.1/
https://pypi.org/project/six/1.17.0/
https://pypi.org/project/threadpoolctl/3.8.0/
https://pypi.org/project/tzdata/2026.6/
