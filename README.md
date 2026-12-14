# Fashion-MNIST CNN experiments

Проект посвящён исследованию классификации Fashion-MNIST с помощью небольшой CNN и сравнению моделей, обученных на полной и сокращённой обучающих выборках.

## Текущий статус

В проекте реализованы:

- базовая модель на полной обучающей выборке `F`;
- базовая модель на сокращённой выборке `F-A`;
- стратифицированное разбиение `F-A` и `F-B`;
- двухэтапное обучение с early stopping;
- автоматический выбор GPU CUDA;
- сохранение checkpoint, истории обучения, метрик и матриц ошибок;
- проверка устойчивости ошибок при пяти запусках CNN с разными seed;
- EDNNA для итеративного отбора дополнительных изображений;
- равномерный случайный отбор такого же количества изображений;
- случайный отбор по долям ошибок истинных классов;
- отдельный бинарный эксперимент для двух наиболее путаемых классов `T-shirt/top` и `Shirt`;
- итоговое сравнение Accuracy, Macro-F1 и направленных ошибок;
- единая сводная таблица всех найденных экспериментов.

Для EDNNA реализованы критерии остановки: достижение целевой validation accuracy, исчерпание бюджета дополнительных изображений и отсутствие подходящих кандидатов в `F-B`. В актуальных запусках использовались фиксированный `seed = 42`, `F-A = 2000` или `F-A = 5000`, а также бюджеты, заданные для конкретной конфигурации эксперимента.

В отдельных запусках EDNNA сравнивались два представления объектов — `logits` и `embeddings` — и два варианта условия отбора: `condition1_lt` (`candidate_distance < wrong_class_distance`) и `condition2_gt` (`candidate_distance > wrong_class_distance`).

## Данные и разбиение

Fashion-MNIST разделён следующим образом:

- исходная train-выборка — 60 000 изображений;
- train — 54 000 изображений;
- validation — 6 000 изображений;
- test — 10 000 изображений.

Для экспериментов с ограниченным объёмом данных исходная train-выборка разделена стратифицированно:

- `F-A = 2000`, `F-B = 52000`;
- `F-A = 5000`, `F-B = 49000`;
- в более ранних запусках `F-A = 10800`, `F-B = 43200`.

Разбиение выполнено с фиксированным `seed = 42`. Validation и test не входят в `F-A` и `F-B`.

Нормализация рассчитывается отдельно для соответствующей обучающей выборки и не использует test-данные.

## Архитектура и обучение

Используется CNN из файла [`src/model.py`](src/model.py):

- два сверточных блока `Conv2d + BatchNorm + ReLU + MaxPool`;
- полносвязный слой на 64 признака;
- `Dropout(0.3)`;
- выходной слой на 10 классов.

Параметры обучения:

- оптимизатор — Adam;
- начальный learning rate — `0.001`;
- learning rate второго этапа — `0.0001`;
- weight decay — `0.0001`;
- batch size — `128`;
- максимум — 100 эпох на каждый этап;
- early stopping — после 10 эпох без улучшения Validation Loss;
- критерий выбора checkpoint — минимальный Validation Loss.

После первого этапа learning rate уменьшается в 10 раз, затем обучение продолжается с тем же критерием остановки.

## Результаты базовых моделей

| Эксперимент | Train size | Validation accuracy | Test accuracy | Macro-F1 | Лучшая эпоха |
|---|---:|---:|---:|---:|---:|
| Полная выборка `F` | 54 000 | 93.12% | 92.00% | 91.97% | 24 |
| `F-A = 2000` | 2 000 | 87.23% | 86.11% | 86.08% | — |
| `F-A = 5000` | 5 000 | 88.97% | 88.00% | 87.99% | — |

Для обеих моделей наиболее сложным классом является `Shirt`. На полной модели суммарное число ошибок между `T-shirt/top` и `Shirt` составляет 188, для `F-A` — 223.

## EDNNA и случайные стратегии

Дополнительные изображения выбираются из `F-B`, а затем модель заново обучается на расширенной выборке `F-A`. Для корректного сравнения случайные стратегии используют такое же количество добавленных изображений, как и EDNNA.

| Эксперимент | Размер train | Test Accuracy | Macro-F1 |
|---|---:|---:|---:|
| `F-A = 2000` baseline | 2 000 | 0.8611 | 0.860816 |
| EDNNA, logits, `condition1_lt` | 3 000 | 0.8648 | 0.864377 |
| EDNNA, embeddings, `condition1_lt` | 3 000 | 0.8646 | 0.865412 |
| EDNNA, logits, `condition2_gt` | 3 000 | 0.8491 | 0.849064 |
| Random uniform, `F-A = 2000` | 3 000 | 0.8640 | 0.863233 |
| Random by error class, `F-A = 2000` | 3 000 | 0.8579 | 0.857989 |
| `F-A = 5000` baseline | 5 000 | 0.8800 | 0.879913 |
| EDNNA, `F-A = 5000`, +1500 | 6 500 | 0.8854 | 0.885213 |

На конфигурации `F-A = 2000` вариант EDNNA с logits и условием `condition1_lt` дал небольшое улучшение относительно baseline, а условие `condition2_gt` ухудшило результат. Это показывает, что качество чувствительно к конкретному правилу отбора. В конфигурации `F-A = 5000` EDNNA также улучшил результат относительно baseline, но вывод следует делать по нескольким запускам с разными seed.

Для направленных ошибок между `Shirt` и `T-shirt/top` получены следующие результаты:

| Эксперимент | `Shirt → T-shirt/top` | `T-shirt/top → Shirt` | Всего ошибок |
|---|---:|---:|---:|
| `F-A = 2000` baseline | 139 | 116 | 255 |
| EDNNA, logits, `condition1_lt` | 146 | 120 | 266 |
| EDNNA, embeddings, `condition1_lt` | 118 | 144 | 262 |
| EDNNA, logits, `condition2_gt` | 158 | 119 | 277 |
| Random uniform, `F-A = 2000` | 137 | 105 | 242 |
| Random by error class, `F-A = 2000` | 137 | 103 | 240 |

В конфигурации `F-A = 2000` EDNNA не уменьшил суммарное число ошибок между `Shirt` и `T-shirt/top` относительно baseline: для двух вариантов `condition1_lt` оно составило 262 и 266 против 255 у baseline. Поэтому по текущим данным преимущество EDNNA над случайным отбором не подтверждено.

## Эксперимент 2: два наиболее путаемых класса

В отдельном эксперименте из validation confusion matrix модели на `F-A` были выбраны два класса с наибольшим суммарным числом взаимных ошибок: `T-shirt/top` и `Shirt`. Обучение выполнялось как бинарная классификация с фиксированным seed `42`. Из `F-B` добавлялось одинаковое количество изображений каждого класса.

Проверены два размера начальной выборки `A` и случайные сбалансированные контроли:

| Метод | Размер A | Размер train | Validation Accuracy | Test Accuracy | Macro-F1 | Ошибки между классами |
|---|---:|---:|---:|---:|---:|---:|
| Baseline A | 1000 | 1000 | 0.8583 | 0.8465 | 0.8462 | 307 |
| Отбор по центру `/3` | 1000 | 3000 | 0.9000 | 0.8695 | 0.8690 | 261 |
| Случайный сбалансированный отбор | 1000 | 3000 | 0.8908 | 0.8695 | 0.8695 | 261 |
| Baseline A | 2000 | 2000 | 0.8875 | 0.8690 | 0.8690 | 262 |
| Отбор по центру `/2` | 2000 | 6000 | 0.9067 | 0.8880 | 0.8880 | 224 |
| Случайный сбалансированный отбор | 2000 | 6000 | 0.9025 | 0.8765 | 0.8765 | 247 |

Лучший результат получен при `A = 2000` и отборе по центру с условием `/2`: Test Accuracy выросла с `0.8690` до `0.8880`, а число взаимных ошибок уменьшилось с `262` до `224`. Этот результат лучше случайного сбалансированного отбора при том же размере train: `0.8880` против `0.8765` по Test Accuracy и `224` против `247` ошибок.

При `A = 1000` отбор по центру `/3` и случайный отбор дали одинаковую Test Accuracy `0.8695`; случайный вариант имел немного больший Macro-F1. Поэтому преимущество отбора по центру не является универсальным и зависит от размера начальной выборки и строгости условия.

Более строгие условия не всегда позволяют сформировать требуемую выборку: при `/4` для `A = 1000` не хватило кандидатов, а при `/3` для `A = 2000` также оказалось недостаточно объектов одного из классов. Сводная таблица сохранена в [`experiment2_two_class_comparison.csv`](experiments/fashion_mnist/comparison/experiment2_two_class_comparison.csv).

## Эксперименты 3–5

После эксперимента 2 были проверены варианты, предложенные для изменения расстояния и представления объектов. Во всех трёх запусках использовались те же два класса, фиксированный `seed = 42`, начальная выборка `A = 1000` и добавление по 1000 изображений каждого класса. Условие эксперимента 3 трактовалось следующим образом:

```text
K1: d1 < d / 2 и d2 < d
K2: d2 < d / 2 и d1 < d
```

| Эксперимент | Представление | Расстояние | Результат |
|---|---|---|---|
| Эксперимент 3 | embeddings | cosine | Остановлен: для `Shirt` найдено 992 из 1000 кандидатов |
| Эксперимент 4 | embeddings | нормированное L2 | Остановлен: для `Shirt` найдено 429 из 1000 кандидатов |
| Эксперимент 5 | logits | нормированное L2 | Test Accuracy — 0.8570, Macro-F1 — 0.8570 |

Эксперимент 5 выполнился успешно. По сравнению с baseline Test Accuracy увеличилась с `0.8465` до `0.8570`, а количество взаимных ошибок между `T-shirt/top` и `Shirt` уменьшилось с `307` до `286`. Однако результат оказался хуже эксперимента 2 и случайного сбалансированного отбора, для которых Test Accuracy составила `0.8695`.

Остановка экспериментов 3 и 4 является результатом выполнения ограничения по количеству кандидатов, а не ошибкой обучения: при заданном условии невозможно было добавить требуемые 1000 изображений класса `Shirt`. Для эксперимента 5 сохранены checkpoint, история обучения, метрики, выбранные индексы и график объектов в пространстве logits.

## Единая таблица экспериментов

Сводная таблица собирается из metadata и метрик всех папок в `experiments/fashion_mnist/`:

[`all_experiments_summary.csv`](experiments/fashion_mnist/comparison/all_experiments_summary.csv)

Для бинарного эксперимента используется отдельная таблица [`experiment2_two_class_comparison.csv`](experiments/fashion_mnist/comparison/experiment2_two_class_comparison.csv), содержащая baseline, отбор по центру и случайный сбалансированный отбор для `A = 1000` и `A = 2000`.

Расширенное сравнение экспериментов 2–5 сохранено в [`experiment2_5_two_class_comparison.csv`](experiments/fashion_mnist/comparison/experiment2_5_two_class_comparison.csv).

Она содержит начальный и итоговый размер train, число добавленных изображений, представление, условие EDNNA, финальную и лучшую validation accuracy, номер лучшей итерации, test accuracy, Macro-F1, направленные ошибки, причину остановки, seed и устройство. Для старых запусков, где конфигурация не была записана в metadata, указано `не записано`.

## Проверка устойчивости ошибок

Одна архитектура CNN была обучена пять раз с seed `42, 43, 44, 45, 46`. Все модели проверялись на одной контрольной validation-выборке из 6 000 изображений.

Для каждого изображения вычислялась частота ошибки:

```text
q(x) = число моделей, ошибшихся на x / 5
```

Результаты:

- Accuracy отдельных запусков: от 90.15% до 90.57%;
- множество изображений, на которых ошиблась хотя бы одна модель: 947 из 6 000;
- среднее `q(x)` по этому множеству: `0.6097`;
- значения `q_average` по классам: от `0.4545` до `0.7294`.

Таким образом, общая точность моделей достаточно стабильна, но полная модельная независимость ошибок не подтверждена: ошибки отдельных изображений заметно зависят от случайной инициализации CNN. Поэтому результаты EDNNA требуют дополнительного согласования критерия отбора устойчивых ошибок.

## Структура проекта

```text
configs/       конфигурации экспериментов
data/          локальный Fashion-MNIST; не хранится в Git
experiments/   checkpoint, история, метрики, графики и индексы
notebooks/     исследовательский Jupyter Notebook
src/           загрузка данных, модель, обучение и предсказания
```

Основные файлы:

- [`notebooks/01_fashion_mnist_exploration.ipynb`](notebooks/01_fashion_mnist_exploration.ipynb) — основной эксперимент;
- [`src/model.py`](src/model.py) — архитектура CNN;
- [`src/train.py`](src/train.py) — обучение и двухэтапный scheduler;
- [`src/data.py`](src/data.py) — загрузка и подготовка данных;
- [`configs/fashion_mnist_baseline.json`](configs/fashion_mnist_baseline.json) — параметры запуска.

## Установка

Из корневой папки репозитория:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Для запуска на NVIDIA GPU установите CUDA-сборки PyTorch:

```powershell
python -m pip install --force-reinstall `
  "torch==2.6.0+cu124" `
  "torchvision==0.21.0+cu124" `
  --index-url https://download.pytorch.org/whl/cu124 `
  --extra-index-url https://pypi.org/simple
```

Проверка GPU:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

Ожидается `True` и название NVIDIA GPU.

## Запуск ноутбука

Откройте:

```text
notebooks/01_fashion_mnist_exploration.ipynb
```

В VS Code выберите kernel из окружения `.venv`, затем выполните ячейки сверху вниз. Устройство выбирается автоматически:

```python
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)
```

Основные результаты сохраняются в:

```text
experiments/fashion_mnist/baseline/
experiments/fashion_mnist/fa_baseline/
experiments/fashion_mnist/model_stability/
experiments/fashion_mnist/ednna/
experiments/fashion_mnist/ednna_plus20/
experiments/fashion_mnist/ednna_plus30/
experiments/fashion_mnist/fa_baseline_2000/
experiments/fashion_mnist/fa_baseline_5000/
experiments/fashion_mnist/ednna_fa2000_add1000_logits_condition1_lt/
experiments/fashion_mnist/ednna_fa2000_add1000_embeddings_condition1_lt/
experiments/fashion_mnist/ednna_fa2000_add1000_logits_condition2_gt/
experiments/fashion_mnist/random_selection_fa2000_add1000/
experiments/fashion_mnist/random_selection/random_uniform/
experiments/fashion_mnist/random_selection/random_by_error_class/
experiments/fashion_mnist/experiment2_k0_k6_a1000_div3/
experiments/fashion_mnist/experiment2_k0_k6_a1000_random_balanced/
experiments/fashion_mnist/experiment2_k0_k6_a2000_div2/
experiments/fashion_mnist/experiment2_k0_k6_a2000_random_balanced/
experiments/fashion_mnist/experiment3_k0_k6_a1000_cosine_embeddings_dhalf/
experiments/fashion_mnist/experiment4_k0_k6_a1000_l2_embeddings_dhalf/
experiments/fashion_mnist/experiment5_k0_k6_a1000_l2_logits_dhalf/
experiments/fashion_mnist/comparison/
```

В частности, проверка устойчивости ошибок сохраняется в:

```text
experiments/fashion_mnist/model_stability/metrics/q_average_by_class.csv
experiments/fashion_mnist/model_stability/metrics/per_image_error_frequency.csv
experiments/fashion_mnist/model_stability/figures/q_average_by_class.png
```

Сводные таблицы сравнения сохраняются в:

```text
experiments/fashion_mnist/comparison/all_models_comparison_with_random.csv
experiments/fashion_mnist/comparison/directed_errors_comparison_with_random.csv
experiments/fashion_mnist/comparison/all_experiments_summary.csv
experiments/fashion_mnist/comparison/experiment2_two_class_comparison.csv
experiments/fashion_mnist/comparison/experiment2_5_two_class_comparison.csv
```
