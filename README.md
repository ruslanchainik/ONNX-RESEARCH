# ONNX-бенч: sklearn / PyTorch против ONNX Runtime (Python vs C++)

Работа посвящена сравнению производительности инференса предобученных
моделей машинного обучения в их нативной среде (Python: scikit-learn,
PyTorch) и через ONNX Runtime, в том числе из нативного бинарного
приложения на C++. Две модели обучаются на одном табличном датасете,
экспортируются в формат ONNX и измеряются на идентичных входах в четырёх
конфигурациях. C++-часть реализована через фабричный паттерн, изолирующий
точку входа от реализации конкретного inference-движка.

## Постановка эксперимента

Датасет: `sklearn.datasets.load_digits` — 10 классов, 64 признака, 1797
примеров (360 в тестовой выборке). Размер выбран так, чтобы инференс
укладывался в субмиллисекундный диапазон и накладные расходы среды
исполнения становились наблюдаемой долей общего времени.

Модели:
- `RandomForestClassifier`: 200 деревьев, `random_state=42`.
- `MLP`: `Linear(64,64) → ReLU → Linear(64,32) → ReLU → Linear(32,10)`,
  200 эпох full-batch Adam, кросс-энтропийная функция потерь,
  `torch.manual_seed(42)`.

Конфигурации инференса:
1. scikit-learn RandomForest, нативный `predict_proba` (Python).
2. RandomForest, экспортированный в ONNX, через `onnxruntime` (Python).
3. PyTorch MLP, eager-режим, CPU, однопоточный, `no_grad` (Python).
4. PyTorch MLP, экспортированный в ONNX, через `onnxruntime` (Python).
5. RandomForest ONNX через `Ort::Session` (C++).
6. MLP ONNX через `Ort::Session` (C++).

Регистрируемые метрики:
- cold latency — первый вызов после загрузки модели, как оценка
  стоимости инициализации графа;
- среднее, p50, p95, min на 1000 измеряемых прогонах после 50
  прогревочных;
- дельта RSS относительно загрузки модели (Python) и peak working set
  процесса (C++);
- максимальная абсолютная разность выходов ONNX-модели и нативной
  как контроль корректности экспорта.

## Результаты

![Сравнение движков](results/comparison.png)

**RandomForest** — батч=1 / батч=360 (среднее, мс):

| Движок | batch=1 | batch=360 | RSS |
|---|---:|---:|---:|
| sklearn (Win/Python) | 7.21 | 13.97 | +10.2 MB |
| ORT (Win/Python) | 0.035 | 5.03 | +24.4 MB |
| **ORT (Linux/C++)** | **0.019** | 9.42 | 95 MB total |

**MLP** — батч=1 / батч=360 (среднее, мс):

| Движок | batch=1 | batch=360 | RSS |
|---|---:|---:|---:|
| PyTorch eager (Win/Python) | 0.070 | 0.159 | +0.05 MB |
| ORT (Win/Python) | 0.016 | 0.082 | +0.06 MB |
| **ORT (Linux/C++)** | **0.0047** | 0.080 | 18.7 MB total |

Корректность экспорта: максимальная абсолютная разность выходов между
нативной и ONNX-версиями составила `1 × 10⁻⁶` для RandomForest и `0` для
MLP.

### Обсуждение

1. **Доминирование Python-оверхеда на малых батчах.** На batch=1
   RandomForest через ORT в C++ работает примерно в 380 раз быстрее
   нативного `sklearn.predict_proba`. Объяснение — в распределении
   времени: при размере входа в один пример обход 200 деревьев сам по
   себе занимает десятки микросекунд, а нативная реализация scikit-learn
   тратит большую часть времени на Python-уровневые вызовы вокруг
   обхода. ONNX Runtime компилирует ансамбль в единый оператор
   `TreeEnsembleClassifier`, исключая интерпретационную надбавку.

2. **Дополнительный выигрыш C++ над Python-ORT.** На batch=1 нативный
   C++-бинарь оказывается в 2–3 раза быстрее Python-обёртки над тем же
   ORT. Источник — устранение накладных расходов `pybind11` и
   взаимодействия с GIL вокруг и без того микросекундного вызова. На
   batch=360 эта разница нивелируется, поскольку доминирующим становится
   время работы над самим тензором.

3. **Расход памяти как издержка перехода на ORT.** Для RandomForest
   дельта RSS составляет +10 MB в нативной scikit-learn-версии и
   +24 MB при использовании ORT в Python. Полный working set C++-процесса
   с загруженной разделяемой библиотекой ORT и моделью — около 95 MB.
   В сценариях с большим числом параллельных процессов эта составляющая
   становится значимой.

4. **Дефект конвертации binary-классификации в skl2onnx.** При
   экспорте `RandomForestClassifier` с двумя классами через
   `skl2onnx 1.20` (в комбинации с scikit-learn 1.7 и 1.8) во второй
   выход подаётся не вектор вероятностей, а величина вида
   `[−p₁, p₁]`, нарушающая условие нормировки и приводящая к
   некорректной метке для примеров, уверенно отнесённых к классу 0
   (`argmax` выбирает класс 1). На многоклассовых задачах дефект не
   воспроизводится, что и послужило причиной выбора `load_digits`
   в качестве основного датасета.

## Структура

```
models/    rf.pkl, rf.onnx, mlp.pt, mlp.onnx (+ mlp.onnx.data),
           X_test.npy/.bin, y_test.npy, meta.json
python/    train_and_export.py — обучение + конвертация в ONNX
           bench.py             — Python-бенч 4 движков
           dump_xtest.py        — X_test.npy → X_test.bin (raw float32) для C++
           plot.py              — сводный график
cpp/       CMakeLists.txt
           src/IModel.hpp           — интерфейс инференса
               ModelFactory.{hpp,cpp} — реестр бэкендов
               OrtModel.cpp          — реализация поверх Ort::Session
               main.cpp              — бенч, такой же как в Python
results/   python_bench.csv, cpp_bench_rf.txt, cpp_bench_mlp.txt,
           comparison.png
```

## Воспроизведение

### Python (Windows-хост)

```powershell
# создаём изолированный venv, чтобы не конфликтовать с системным Python 3.14
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -U pip
.\.venv\Scripts\python.exe -m pip install "scikit-learn<1.8" "numpy<2" `
    skl2onnx onnx onnxruntime torch psutil joblib onnxscript matplotlib

# обучение + экспорт + бенч + график
.\.venv\Scripts\python.exe python\train_and_export.py
.\.venv\Scripts\python.exe python\bench.py
.\.venv\Scripts\python.exe python\dump_xtest.py
.\.venv\Scripts\python.exe python\plot.py
```

При появлении ошибок кодировки в консоли Windows (`torch.onnx.export`
печатает символ ✅, не поддерживаемый cp1251) следует выставить
`$env:PYTHONUTF8="1"`.

### C++ (WSL/Ubuntu)

В WSL нужны `g++` и `cmake`:

```bash
sudo apt-get update && sudo apt-get install -y build-essential cmake wget
```

Скачиваем релиз ONNX Runtime для Linux x64 (один раз):

```bash
cd /tmp
wget https://github.com/microsoft/onnxruntime/releases/download/v1.20.0/onnxruntime-linux-x64-1.20.0.tgz
tar xzf onnxruntime-linux-x64-1.20.0.tgz
```

Собираем и запускаем:

```bash
cd ~/onnx_bench   # или /mnt/c/rep/onnx_bench
cmake -S cpp -B cpp/build \
      -DONNXRUNTIME_ROOT=/tmp/onnxruntime-linux-x64-1.20.0 \
      -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j

LD_LIBRARY_PATH=/tmp/onnxruntime-linux-x64-1.20.0/lib \
    ./cpp/build/bench models/rf.onnx  models/X_test.bin 64 360 1000
LD_LIBRARY_PATH=/tmp/onnxruntime-linux-x64-1.20.0/lib \
    ./cpp/build/bench models/mlp.onnx models/X_test.bin 64 360 1000
```

### Параметры бенча

`bench <model.onnx> <X_test.bin> <n_features> <n_test> [n_hot=1000]`

`X_test.bin` — row-major дамп тестовой матрицы в формате float32,
формируется скриптом `python/dump_xtest.py`. Минималистичный формат
выбран сознательно: C++-сторона не зависит ни от Python-runtime, ни от
сериализации NumPy.

## Оговорки и ограничения

- Замеры Python-конфигураций выполнены на Windows-хосте, C++ — в
  WSL2/Ubuntu на той же машине. Различия в планировщике и аллокаторе
  между ОС вносят дополнительный шум, однако порядок наблюдаемых
  величин и качественная картина (доминирование Python-оверхеда на
  малых батчах) от выбора ОС не зависят.
- Все движки запускались в однопоточном режиме
  (`intra_op_num_threads=1`, `torch.set_num_threads(1)`).
  Многопоточная конфигурация требует отдельного исследования: ORT
  масштабируется по числу ядер лучше scikit-learn, но на размере
  батча порядка единицы накладные расходы на синхронизацию могут
  нивелировать выигрыш.
- Оценка p95 по 1000 прогонам на микросекундных вызовах чувствительна
  к посторонним факторам (GC, планировщик); для интерпретации
  предпочтительнее средние значения и p50.
