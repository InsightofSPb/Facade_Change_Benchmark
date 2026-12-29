# Указатель компонентов и рабочих сценариев

Актуализирован 2026-11-17 для `dev_late`. Научные решения находятся в
[master-map](2026-11-17_dissertation_research_master_map.md), правила изменений —
в [AGENTS.md](../AGENTS.md). Здесь выбирают владельца операции и его runbook.
Дата в имени исходника не определяет его актуальность. Для активной работы
используйте `dev_late`; команды переключения на прежние ветки в датированных
протоколах относятся к воспроизведению их исходных запусков.

## Владельцы операций

В командах `workflow` означает `python -m facade_change workflow`.
Пути конфигураций ниже — примеры формата; личные пути и веса задаются явно.

| Направление / операция | Канонический владелец и потребители | Команда / конфигурация | Проверки | Подробная инструкция |
| --- | --- | --- | --- | --- |
| D: COCO, идентичность, split | `data.py` читает COCO; `dataset_setup.py` и `preparation.py` готовят manifest/split; потребители — semantic dataset и crop export | `workflow prepare dataset`; `configs/2026-10-03_dataset.example.json`, `2026-10-03_metadata_rules.json` | `test_dataset_setup.py`, `test_facade_split_v4.py`, `test_semantic_leakage.py`, `test_dataset_extension_guard.py` | [Подготовка](2026-10-11_two_path_dataset_preparation.md) |
| D: геометрия и исходный RGB | `alignment.py`, `geometry.py`, `alignment_session.py`, `saved_geometry.py` | `workflow prepare align-all` → `workflow prepare crop-histories --pipeline …` | `test_alignment_session.py`, `test_batch.py`, `test_crop_dataset.py`, `test_core.py` | [RGB ниже](#rgb-baseline), [истории](2026-10-25_history_features.md) |
| D/V: истории и признаки | `history_features.py`; потребители — history models, spatial change, agentic history | `workflow prepare crop-histories/history-features`; `configs/methods.example.json` | `test_history_features.py`, `test_temporal_inputs.py` | [Контракт истории](2026-10-25_history_features.md) |
| D/X: входы пар и целевые маски | `annotation_targets.py`, `crop_benchmark.FrozenCrops/ExportCrops`; потребители — crop benchmark и history targets | `workflow prepare targets`, `workflow benchmark crops`; `--targets-run`, `--branches`, явный источник | `test_2026-10-25_history_targets.py`, `test_hypothesis_dataset.py`, `test_alignment_session.py` | [Цели](2026-10-25_history_targets.md), [парный протокол](2026-10-25-crop-benchmark.md) |
| V: детекторы и модели | `methods/registry.py`, `methods/base.py`, `methods/remote.py`; потребители — benchmark, real history и `agentic/pipeline.py` | `workflow benchmark synthetic`; `configs/methods.example.json`, `benchmark.example.json` | `test_method_registry.py`, `test_method_workers.py`, `test_common_runner.py` | [Общий runner](2026-10-04_common_runner.md) |
| V: состояние одного кадра | `segmentation/` и `semantic_training.py`; semantic routes используют адаптеры `scripts/real_eval/semantic_adapters.py` | `workflow train segmentation`, `workflow benchmark segmentation --evaluate-run …` | `test_segmentation_metrics.py`, `test_segmentation_train.py`, `test_semantic_adapters.py` | [Сегментация](2026-10-11_dino_semantic_training.md) |
| V: парные метрики и агрегация | `hypothesis_benchmark.py` — synthetic H0/H1; `real_gt_metrics.py` — бинарные counts/метрики реальных переходов; `real_gt_slices.py` вызывает те же формулы и добавляет классовый ROI; `crop_benchmark.Macro` — crop protocol | `workflow benchmark synthetic/crops/metrics`; разные явные protocols | `test_hypothesis_benchmark.py`, `test_real_gt_metrics.py`, `test_real_gt_slices.py`, `test_workflow.py` | [H0/H1](2026-10-04_h0h1_benchmark.md), [реальные метрики](2026-10-17_real_eval_tools.md) |
| V: PREVIOUS/EARLIEST/HISTORY | `research/2026-11-04_history_benchmark.py`; dispatch из `scripts/real_eval/real_temporal_night.py` | `workflow prepare real`, `workflow benchmark pilot/real`; frozen prepared manifest | `test_2026-11-04_history_benchmark.py`, `test_temporal_history.py` | [Канонический benchmark](2026-11-04-canonical-history-benchmark.md) |
| V: анализ сохранённых карт | `data_analysis/2026-11-06_history_fusion.py`, `2026-11-08_memory_evaluate.py`, `2026-11-08_memory_followups.py`; transition bank принадлежит `research/2026-11-08_transition_bank.py` | `python -m data_analysis history-fusion/memory-evaluate/memory-followups --help` | `test_data_analysis.py` подключает датированные component tests | [Fusion](2026-11-06-history-fusion.md), [память](2026-11-08-variability-memory.md), [follow-ups](2026-11-08-memory-followups.md) |
| V: три сценария истории | `research/2026-11-08_history_scenarios_*`; один CLI `data_analysis/2026-11-08_history_scenarios.py` | `python -m data_analysis history-scenarios`; `configs/2026-11-08_history_three_scenarios.json` и reduced config | `test_2026-11-08_history_scenarios_*.py` через `test_data_analysis.py` | [Основной опыт](2026-11-08-history-three-scenarios.md), [reduced-профиль](2026-11-09-history-three-scenarios-reduced.md) |
| D/V/R: run, cache и provenance | `io.py` — файлы/hashes; `history_features.Fingerprints` — входы; `2026-10-14_temporal_experiment.RunStore` — журнал; `agentic/runner.py` адаптирует его, `agentic/store.py` хранит предметные наблюдения | явные `--out`, source/config/model hashes; resume только у backend | `test_temporal_experiment.py`, `test_benchmark_results.py`, `test_2026_11_08_agentic_store.py`, history storage tests | [RunStore](2026-10-14_temporal_experiment.md), [agentic](2026-11-08-change-agentic-rag.md) |
| R: визуальный инструмент | `agentic/tools.ToolService`, `agentic/pipeline.prepare_case`; те же RemotePool/registry и geometry, что у benchmark | `workflow agentic run/history/check`; `configs/2026-11-08-agentic.example.json` | `test_2026_11_08_agentic_pipeline.py`, `test_2026_11_08_agentic_tool_regressions.py`, `test_2026_11_08_agentic_support.py` | [Pair/history tools](2026-11-08-change-agentic-rag.md) |
| R: архивный ответ и exposure | `agentic/2026-11-15_www_archive.py`, `2026-11-15_www_runner.py` (`_expose_archive`, `_condition`); evidence → message blocks → финальный ответ | `workflow agentic www`; публичный questions/index и protocol | `test_2026_11_15_www.py`, `test_2026_11_15_www_smoke.py`, `test_2026_11_17_www_action_debug.py` | [WWW](2026-11-15-www-qa.md); [review](2026-11-16-www-rgb-qa-policy.md), [выбор действия](2026-11-16-www-tool-selection.md) |
| R: inspection и общие контракты | `agentic/2026-11-10_inspection*`; identity validator — `2026-11-16_www_identity.py`, inspection задаёт pending-policy; строгий JSON — `io.strict_json_decoder`, схемы ответов остаются разными | `workflow agentic inspection`; `configs/2026-11-10-inspection-protocol.example.json` | `test_2026-11-10_inspection.py`, `test_2026-11-16_inspection.py`, resource verification через `test_workflow.py` | [Inspection](2026-11-10-adaptive-visual-inspection.md), [подготовка cohort](2026-11-16-cvpr-smoke-preparation.md) |
| D/V/R: галереи | `gallery/`, `visualization.py`, `agentic/report.py`; launcher-ы лишь передают аргументы | `workflow gallery …`; явный сохранённый run/bundle | `test_saved_galleries.py`, `test_real_temporal_report.py`, `test_2026_11_08_agentic_report.py` | [Atlas](2026-10-18-facade-atlas.md), соответствующий runbook сценария |

Пути без каталога относятся к `facade_change/`; real_gt-модули —
к `scripts/real_eval/`, тесты — к `tests/`. Наличие части evaluators в scripts
сохраняет действующие контракты frozen runs; их имена не означают дубли алгоритма.

## Обучение семи моделей

По умолчанию обучаются шесть моделей. Для седьмой, MSDZip MOD256,
добавьте `--with-mod256` при первом запуске очереди обучения.

Сначала сохраните маски и аугментации и проверьте баланс классов.
При замене прежней разметки добавьте `--replace-old-labels` только к первой команде.

```bash
python -s -u -m facade_change workflow train cd-base --prepare-only
```

Две таблицы CSV сохраняются в `pipeline_full`. Повторно вывести статистику
по готовым файлам можно командой `python -s -u -m facade_change workflow gallery class-balance`.
Отдельный режим `--from-crops` у команды галереи создаёт временную копию данных.

Запустите обучение на сохранённых данных. Скрипт проверит контрольные суммы
и использует те же пары и аугментации. Если пропустить шаг подготовки на новом
наборе, команда обучения сама подготовит данные.

```bash
python -s -u -m facade_change workflow train cd-base
```

Команда использует `~/Facade_Change_Benchmark/pipeline_full/crops` после
`prepare crops-all`. Переопределить корень данных можно через `--root`,
видеокарту через `--device cuda:0`. Для просмотра очереди достаточно
`--plan-only`. Локальные пути к DINOv2 ViT-S/14, RSCD, py_utils и весам PSCD
берутся из настроек CD и кэша. При необходимости передайте `--methods-config`.
Для обучения требуется CUDA. Подготовка и статистика работают без GPU и весов.
Сравнение и подбор порогов выполняются отдельно.

Для каждой модели используется одна конфигурация с seed 42. Обновление
весов идёт на TRAIN, выбор эпохи на VAL. TEST исключён из этих операций.

`cd-base` и `cd-all` предполагают полную разметку целевых классов в COCO.
Пустой участок, включая целый снимок без полигонов, имеет нулевые метки
по всем 11 классам, включая `ORNAMENT_INTACT`. Дополнительного класса фона нет.
Два пустых участка на общей валидной области дают 0. Появление, исчезновение
или смена класса дают 1 с прежним допуском в один пиксель на границах.
Вне общей области, в пикселях `iscrowd` и `ignore`, при отсутствии данных
и при неоднозначной границе ставится 255. Пропущенный полигон или смена
видимости может дать ложное изменение. Для отдельных команд подготовки
парных масок и историй этот режим включается флагом `--coco-background`.

Для перехода со старого запуска остановите его и один раз добавьте к
`train cd-base` флаг `--replace-old-labels`. Команда проверяет нарезку,
удаляет старые цели в `pipeline_full/cd/training/targets`, производные
данные, веса и отчёты этой очереди в `training/shared`. При повторном
запуске с новой схемой обучение продолжается с сохранённого состояния.
Разбивка, совмещения, исходные кропы и предобученные веса сохраняются.

| Модели в порядке обучения | Данные и обучаемые параметры | Эпохи | Выбор на VAL |
|---|---|---:|---|
| MSDZip ABS, опционально MOD256 | Реальные пары RSCD, независимые блоки 9×9, одинаковые позиции байтов с меткой 0 по COCO | 5 | Минимум бит на байт на фиксированной выборке стабильных пикселей VAL |
| Semantic DINOv2 Linear, CNN, LoRA | Отдельные снимки и общие фиксированные аугментации. Две головы на замороженных признаках, затем линейная голова с LoRA Q/V ранга 8 в последних четырёх блоках | 20 | Максимум mIoU по фасадам |
| RSCD Facade, RSCD Facade Fine-tuned | Пары с опорным кадром. При замороженном DINOv2 обучаются cross-attention и декодер со случайной инициализацией или с весами PSCD | 10 | Максимум среднего F1 по зданиям |

Для TRAIN скрипт один раз сохраняет оригинал и две версии каждого окна.
Выбор преобразований зависит от seed, SHA-256 исходного снимка и координат окна.
Для одного опорного кропа все методы получают одинаковые параметры. Горизонтальное
отражение применяется с вероятностью 0,5, поворот в пределах ±5°, масштаб
0,95–1,05, сдвиг до 3% по каждой оси. Каждая версия получает одну помеху из
`scenarios` в `configs/2026-12-28_msdzip_h0.json`. Два сценария выбираются
без повторений. Доступны тени, экспозиция, контраст, баланс белого, размытие,
JPEG и перекрытие. За границами области видимости и под перекрытием пиксели
исключаются из разметки. CutMix отключён. На VAL используются только оригиналы.

- DINOv2 получает отдельные снимки, включая одиночные, с синхронно преобразованными масками.
- RSCD получает оба снимка и маску с общей геометрией. Помеха применяется только к позднему снимку.
- MSDZip получает RGB-разность тех же разновременных пар, что и RSCD. На TRAIN и VAL целевые байты выбираются только в видимой области с меткой 0 по COCO. Разметка задаёт позиции расчёта потерь. Контекст блока сохраняет все доступные байты, как при построении карты изменений.

Для DINOv2 используется AdamW с шагом 0,001 и косинусным расписанием.
Для обоих RSCD используется Adam с шагом 0,00004. Размер батча равен 4.
Цели RSCD получены из различий масок COCO с учётом геометрии.
Это приближённая разметка изменений. Неизвестные пиксели имеют метку 255
и исключаются из потерь и метрик. Веса классов в перекрёстной энтропии
обратно пропорциональны частотам известных пикселей TRAIN с аугментациями.
Для F1 берём argmax, суммируем TP, FP и FN внутри здания и усредняем
определённые значения F1. При равенстве сохраняется более ранняя эпоха.

Первый прогноз основан на замере прямого и обратного проходов на GPU без
изменения весов. Он не включает чтение файлов, оптимизатор и запись отчётов.
После каждой эпохи прогноз уточняется по её длительности. Отдельно для
MSDZip замеряется построение карты после прогрева на трёх парах TRAIN без
чтения с диска. Длительности и метрики разных задач напрямую несопоставимы.

Скрипт переиспользует готовые маски из `pipeline_full/cd/training/targets`.
Результаты обучения с общей аугментацией лежат в `pipeline_full/cd/training/shared`.

- `pairs/` содержит пары для MSDZip и RSCD, `augmentations/` содержит кропы DINOv2.
- `msdzip-9x9-real/` содержит веса ABS, `msdzip-9x9-real-mod256/` содержит веса MOD256. Исходные веса на синтетических парах сохраняются в `msdzip-9x9/`.
- `<модель>/best.pth` содержит выбранные веса DINOv2 и RSCD.
- `2026-12-28-timing.html` показывает кривые обучения. Рядом сохраняются CSV и JSON со скоростью, пиком памяти и прогнозом.

Чтобы обучить только MSDZip ABS на готовых парах, используйте
`python -s -u -m facade_change workflow train cd-base --msdzip-only`.
Первый запуск начинает обучение на реальных парах с нуля. Прежняя история
обучения сохраняется в `previous_msdzip` в JSON с замерами времени.

Повторите команду для продолжения. Завершённые модели проверяются по SHA-256.
DINOv2 и RSCD продолжают с последней сохранённой эпохи, MSDZip с сохранённого
шага. При несовпадении настроек или входных данных команда останавливается.
Три исходных варианта RSCD (CMU, Diff-CMU, PSCD) остаются для отдельного сравнения.

## Обучение на историях

```bash
python -s -u -m facade_change workflow train cd-history --with-base
```

Запускайте после старта `cd-base --prepare-only`. Если подготовка ещё идёт,
первыми выполняются шаги для историй. Перед обучением базовых моделей
команда ждёт освобождения каталога подготовки и проверяет наличие готовых входов.
Если они уже готовы, первыми обучаются базовые модели. Для отдельного запуска
историй уберите `--with-base`. Все модели используют `cuda:0` по очереди.

Данные находятся в `pipeline_full/cd`. Замороженная DINOv2 ViT-S/14 один раз
извлекает векторы и токены участков из исходных выровненных кропов для историй
с тремя и более годами наблюдений. Готовый `features/index.json` от
`history-features --min-years 3 --save-patch-tokens` можно использовать сразу.
Признаки каждого снимка вычисляются независимо. Метки из COCO в `labels`
создаются только для TRAIN и VAL. Они отражают разницу последних двух дат
в каждом доступном отрезке истории и требуют отдельной проверки качества.

В стандартной очереди 22 модели. Шесть базовых используют подготовленные аугментации TRAIN.
Остальные 16 обучаются на историях без аугментаций.

В `classifiers` сохраняются Pair, Pooled, GRU, Transformer, Pooled-GRU
и Pooled-Transformer с интервалами между наблюдениями и без них. Ширина
представления равна 128. У GRU два слоя, у Transformer четыре слоя
с четырьмя головами внимания. Pooled-GRU и Pooled-Transformer усредняют
прошлые наблюдения и используют MLP со скрытым слоем шириной 768 и 2048
соответственно. При входе DINOv2 размерности 384 число параметров в каждой
паре отличается менее чем на 1%.

В `spatial` сохраняются Pair, Mean, ConvGRU и ConvGRU-Last с 64 каналами.
Для кропа 224×224 каждый декодер уточняет сетку 16×16 двумя остаточными
блоками на разрешениях 32×32 и 64×64. Карты классов билинейно увеличиваются
до размера разметки. Исходная сетка DINOv2 остаётся прежней.

Время каждого этапа выводится в консоли. Если один этап завершился с ошибкой,
независимые этапы продолжатся, а очередь вернёт ненулевой код.
Для продолжения повторите команду. Оценка на TEST выполняется отдельно.

Проверка дисбаланса по событиям, вошедшим в обучение классификаторов и оценку на VAL

```bash
python -s -u -m facade_change workflow gallery classifier-balance
```

Команда читает метки и сохранённые прогнозы без повторного запуска моделей.
Доля изменений считается по событиям. При расчёте AP каждое здание имеет
одинаковый вес, поэтому AP постоянного прогноза равна среднему долей по зданиям.
Для стабильного класса используется вероятность `1 − P(изменение)`.
Recall и FPR проверяются на сохранённых порогах, FP и FN даны в событиях.

## Сравнение методов CD

Обе команды запускаются из репозитория в WSL. По умолчанию каталог данных
равен `~/Facade_Change_Benchmark`. Его можно сменить через `--root`.

1. `workflow prepare crops-all` читает полный выбор `pipeline_full/alignment/selected`.
   Если он ещё не сохранён, команда ищет единственный завершённый экспорт
   `*review*.json` с ключом текущей галереи в каталоге данных, `pipeline_full`,
   его подкаталоге `alignment` и корне `/mnt/d`. Альтернатива — явный
   `--review-file /путь/к/решениям.json`. Совмещение заново не выполняется.
2. Из `pipeline_full_tests/alignment/selected` берётся состав малой выборки.
   Исходные решения сохраняются. Ссылка `selected-from-full` указывает на
   выбор методов и разбивку из полного набора. Применяется один режим
   `crop-histories` с сеткой 224×224, шагом 192 и покрытием от 80% на снимке.
   В каждой выборке сохраняется каталог `crops`. Команда сверяет координаты,
   снимки, методы, разбивку, контрольные суммы RGB и масок. Пары без общих
   кропов перечисляются отдельно. Для одного набора доступна прежняя
   команда `workflow prepare crop-histories --pipeline ПУТЬ`.
3. [`workflow train cd-base`](#обучение-семи-моделей) обучает базовые модели
   на полном наборе. Оценка методов запускается отдельно.
4. `workflow benchmark cd-all` использует только готовые кропы малой выборки.
   `--plan-only` проверяет привязку выборки и выводит план без записи и инференса.
   Для запуска нужны COCO, локальные исходники и веса. Пути берутся из
   `configs/*methods*.local.json`, `configs/*models*.local.json` в каталоге данных
   и репозитории, локального индекса на D и `configs/methods.example.json`.
   Явный `--methods-config` имеет приоритет. Нейросети используют `cuda:0`.
   JPEG-LS и H.264 запускаются последними.

Чтобы обработать все кропы и истории с готовыми весами, можно начать с короткого списка

```bash
python -s -u -m facade_change workflow benchmark cd-all --no-training \
  --exclude-methods 'jpegls_*' h264_rgb 'msdzip_*' geoscd anychange
```

Для дозапуска замените фильтр на `--methods` со списком имён.
Например, следующая команда добавляет в ту же таблицу только парные карты выбранного метода.

```bash
python -s -u -m facade_change workflow benchmark cd-all --methods msdzip_abs --pairs-only
```

- `--methods` и `--exclude-methods` принимают имена и шаблоны в кавычках.
  Порядок задаёт реестр. Для комбинаций добавляются нужные парные карты.
  Исключение источника исключает зависимые комбинации. Фильтр по имени слоя
  DINOv2 применяется ко всей группе парных карт, вычисляемых за один проход.
- Фильтры и `--pairs-only` отключают обучение. По умолчанию выбранные методы
  с поддержкой историй получают все три режима. Автоматически добавленным
  источникам комбинаций достаточно пар. При выборе DINOv2 также сохраняются
  признаки, косинусные оценки и цели для последующего обучения.
- Результаты дозапусков хранятся по методам в `cd/methods` и `cd/history-parts`.
  Сводка включает совместимые завершённые расчёты. Повторите команду для
  продолжения. Два запуска в одном каталоге одновременно не поддерживаются.

Для сравнения всех методов, включая медленные и межметодные комбинации историй, выполните

```bash
python -s -u -m facade_change workflow benchmark cd-all --no-training
```

Число пар берётся из индекса кропов. Используются все три части выборки.
Модели обучаются на TRAIN. Для пар и историй пороги и гиперпараметры выбираются
на VAL, после фиксации настроек проводится оценка на TEST.
Для пар `--crops` действует протокол `crop-export-clean-val-v2`.
Для каждой непрерывной карты максимизируется F1 на кропах с изменениями
с равным весом зданий. При равенстве выбирается меньшая доля ложных
срабатываний, затем больший порог. Без VAL подбора по другой части нет.
Предыдущие результаты с TRAIN-порогами в новую сводку не попадают.
Сравниваются все семь методов в режимах PREVIOUS, EARLIEST и HISTORY.
При сборке полного сравнения проверяются сохранённые карты отдельных методов.
Повторное использование требует совпадения RGB, маски, кода и настроек модели.
Признаки DINOv2, косинусные оценки и цели из разметки COCO сохраняются.
В `cd/fusion-fixed` сравниваются AND, OR и два вида среднего по сохранённым
картам. Для среднего с нормализацией берутся квантили 1% и 99% на TRAIN.
Обучение объединения карт, классификаторов, пространственных моделей, памяти
и сценариев пропускается. Последующий запуск без флага использует общие
результаты и сохраняет обучаемое объединение отдельно в `cd/fusion`.

Для короткой проверки всех парных методов и историй выполните
`python -s -u -m facade_change workflow benchmark cd-all --smoke-pairs 2`.
Все методы получают одни и те же две пары кропов из TRAIN, выбранные по хешу ID.
Отдельно берутся две короткие истории от трёх лет, по одной
из TRAIN и VAL. Для доступных методов сравнения историй проверяются три режима
и фиксированные комбинации AND. Также строятся признаки DINOv2, косинусные
оценки и маски историй. Порог 0,5 служит для просмотра. Калибровка и обучение
пропускаются. Результаты остаются в
`pipeline_full_tests/cd/2026-12-28-smoke-2` отдельно от основного запуска.

В конце команды видны завершённые этапы, таблица пар по убыванию F1 внутри
каждой части и F1 для трёх режимов истории. Сводка пар также сохраняется
в `2026-12-28-metrics.csv`. В `2026-12-28-report.html` есть подробные метрики
и ссылки на галереи. На двух парах проверяйте работу методов. Например,
при Recall = FPR = 1 метод помечает все оценённые пиксели как изменения.

Для Zstd нужен пакет `zstandard` в Python из строки «Python для CD».
Если предыдущая попытка прервалась в `scd_bench`, выполните
`~/miniconda3/envs/scd_bench/bin/python -s -m pip install 'zstandard>=0.22,<1'`.
Повторите исходную команду. Завершённые этапы используют сохранённые результаты.

Проверить наличие файлов RSCD без сети и GPU можно отдельной командой.

```bash
python -s -m facade_change workflow benchmark cd-all --check-rscd
```

Для получения недостающих файлов добавьте `--setup-rscd` к запуску с
`--smoke-pairs 2`. Сначала проверяются локальные пути, включая старые
запуски сравнения, кэш Torch и каталог `/mnt/d/FacadeModels`. При необходимости
команда получит [код авторов](https://github.com/ChadLin9596/Robust-Scene-Change-Detection/tree/4c9bca71754f140f0af378fb88d5a71e308a8739)
с подмодулем `thirdparties/py_utils` в `~/.cache/facade-change` и недостающие
веса CMU, Diff-CMU и PSCD из [релиза v0.0.0](https://github.com/ChadLin9596/Robust-Scene-Change-Detection/releases/tag/v0.0.0)
в `models` каталога данных. Нужны уже работающий DINOv2 ViT-S/14 и окружение
с CUDA, Torch, torchvision, einops и requests. Проверка файлов не запускает
модели. Совместимость весов проверяется при загрузке.

В [парном протоколе](2026-10-25-crop-benchmark.md) сравниваются 23 варианта
на парах кропов с опорным снимком. Из общего реестра подходят 19 методов.
Для двух вариантов ArIB-BPS и BCM-Net перенос весов на `--crops` пока
не проверен. В DINOv2 карта блока 11 остаётся основной. Флаг `--dino-layers`
включает карты блоков 2, 5, 8, среднее, сумму с весами 1/8, 1/8, 1/4, 1/2
и фиксированную диагностическую голову. Семь карт одной пары хранятся в одном
NPZ. Поле `score_key` в CSV указывает массив. Для каждой карты порог выбирается
по VAL, у методов с готовой бинарной маской сохраняется исходное решение.

Ещё четыре варианта используют OpenZL 0.3.0. Один раз установите пакет в
окружение запуска командой `python -s -m pip install --only-binary=:all: --no-deps openzl==0.3.0`.
Команда ищет подходящий Python в локальных окружениях. Если кодек недоступен,
это видно в отчёте. Остальные методы продолжают работу.

| Вариант | Что измеряется |
| --- | --- |
| `openzl_joint` | Длина кадра OpenZL с одним потоком RGB |
| `openzl_separate` | Длина одного кадра с тремя отдельными потоками R, G и B |
| `b11_openzl` | Среднее карт DINOv2 блока 11 и `openzl_separate` |
| `b11_msdzip_openzl` | Среднее тех же карт и MSDZip ABS |

Как и в CD-011, OpenZL кодирует абсолютную разность RGB в окнах 32×32 с шагом 16
и проверяем точное декодирование. Вне геометрического перекрытия и при
дополнении справа и снизу записываются нули. Для каждого валидного пикселя
усредняется число бит на входной байт по покрывающим его окнам.
Для OpenZL и MSDZip ABS применяется шкала `1 − exp(−b/8)`, где у MSDZip
`b` — средняя отрицательная логарифмическая вероятность байта в битах.
Обе комбинации читают непрерывные карты из `cd/methods` по ID кропа,
сверяют выборку и контрольные суммы и не запускают модели повторно.
У каждой комбинации свой порог по VAL.

В этот список не входят отдельные контрольные сравнения CD-011
(`b11_zstd`, `b11_msdzip`, перестановки пикселей и варианты порядка каналов Zstd).
В эксперименте с пространственным и спектральным контекстом MSDZip MOD256
используются отдельные обучаемые головы и та же построчная развёртка RGB.

В полном режиме [историй от трёх лет](2026-11-04-canonical-history-benchmark.md)
сравниваются PREVIOUS, EARLIEST и HISTORY на общих переходах для RGB-DIFF,
SSIM, LPIPS, DINOv2, Semantic DINO, AnyChange и MSDZip ABS.
Пороги выбираются по VAL. Полный запуск также включает объединение карт,
извлечение признаков, обучение временных классификаторов и пространственных
моделей, память наблюдений и три сценария в сокращённой конфигурации с seed 13.
Данные TRAIN, VAL и TEST учитываются отдельно. Разности разметки COCO служат
приближёнными целями. Здания могли участвовать в обучении старых моделей,
поэтому сравнение диагностическое.

#### MSDZip 9x9

В `cd-all` методы `msdzip_abs`, `msdzip_mod256`, истории ABS и комбинация
`b11_msdzip_openzl` используют `msdzip-blocks9-v1`. Короткая проверка двух пар
из TRAIN выполняется без обучения. При отсутствии новых весов только этот
диагностический режим допускает перенос старых весов. В отчёте сохраняются
исходный тип весов и фактический способ расчёта.

```bash
python -s -u -m facade_change workflow benchmark cd-all \
  --methods 'msdzip_*' --smoke-pairs 2 --pairs-only
```

Команда [`train cd-base`](#обучение-семи-моделей) готовит данные сама.
Для отдельного эксперимента на синтетических H0 можно подготовить данные
по полной нарезке. В этом режиме конфигурация берёт до двух
разных опорных кропов на здание из TRAIN и VAL при перекрытии от 60%.
Для каждого кропа получаем 18 наблюдений с тем же состоянием фасада
и разными условиями съёмки. Реальные пары автоматически стабильными не считаются.

```bash
python -s -u -m facade_change workflow prepare synthetic \
  --crop-run ~/Facade_Change_Benchmark/pipeline_full/crops \
  --config configs/2026-12-28_msdzip_h0.json \
  --out ~/Facade_Change_Benchmark/pipeline_full/cd/h0
```

Обучение использует TRAIN, выбор эпохи по средней длине кода в битах на байт
использует VAL. TEST в подготовку H0 не входит. Для продолжения прерванного
обучения повторите команду с `--resume`.

```bash
python -s -u -m facade_change workflow train msdzip --device cuda:0 \
  --dataset-run ~/Facade_Change_Benchmark/pipeline_full/cd/h0 \
  --out ~/Facade_Change_Benchmark/pipeline_full/cd/msdzip-9x9
```

Для ABS в общей очереди используются веса в `pipeline_full/cd/training/shared/msdzip-9x9-real`.
Для отдельного сравнения с прежними весами укажите путь к ним в
`checkpoint_path` и `"layout": "blocks9"` в настройках метода.
Проверка отклоняет несовместимые веса и известное пересечение обучения
с VAL/TEST или подбора эпохи с TEST. Если в каталоге CD есть результаты
построчной версии, они сохраняются, а новый отчёт получает каталог с суффиксом
`-9x9`. Фотографии и кропы остаются на месте.

**Протокол C2.1.** Сетка начинается в левом верхнем углу, шаг 9, одновременно
обрабатываются до 16 блоков. Внутри блока порядок построчный, каналы RGB
чередуются. Модель предсказывает каждый доступный байт по предыдущим байтам
своего блока. Новый весовой набор по умолчанию использует контекст 32 байта,
который включает пиксель строкой выше при непрерывной опоре. Слева недостающий
контекст заполнен нулями. Новый блок, пропуски и дополнение справа и снизу
сбрасывают контекст. Номер набора параметров определяется смещением байта
в исходном кропе по модулю `batchsize`. Искусственные байты исключены из потерь.

В NPZ хранятся маска `support`, оценка `scores` и средняя по RGB величина
`raw_scores` (−log₂ вероятности в битах на байт). Фактический размер архива
не измеряется. В `summary.json` раздел `msdzip_blocks` содержит время расчёта
без загрузки модели, число блоков и вызовов модели, число байтов, среднюю
оценку и максимум выделенной CUDA-памяти процесса. На CPU максимум CUDA
не определён. Исторический протокол CD-011 сохраняет собственную проверку
совместимости карт. Для воспроизведения старого обучения доступен `--layout rows`.

В `pipeline_full_tests/cd` обновляются `2026-12-28-report.html`, таблица
парных методов `2026-12-28-metrics.csv` и `2026-12-28-status.json`.
Ошибка одного метода не прерывает независимые этапы. При неполном прогоне
код возврата ненулевой. Повторный запуск использует готовые результаты
и штатное продолжение прерванных этапов. При изменении входных данных
команда останавливается, сохраняя предыдущий прогон.

## RGB baseline

После подготовки reviewed RGB crop dataset:

```bash
python -m facade_change workflow prepare synthetic \
  --crop-run /absolute/path/to/crops \
  --config configs/2026-10-04_h0h1_controls.json \
  --out runs/2026-11-17-controls-001
python -m facade_change workflow benchmark synthetic \
  --dataset-run runs/2026-11-17-controls-001 --methods rgb_diff ssim \
  --out runs/2026-11-17-baseline-001
```

Результат: `run.json`, `metrics.json`, `summary.json`,
`threshold_selection.json`, `gallery.html`, карты и маски.
`gallery comparison` ожидает фиксированный набор из шести методов и не является
report-командой для сокращённого RGB/SSIM запуска. Его контракт —
[data_analysis/README](../data_analysis/README.md).
Без локальных данных можно начать с CPU smoke из README.

## Данные и сегментация

`prepare dataset` принимает COCO и RGB. После [проверки совмещений](../README.md#совмещение-фасадов-в-wsl)
`prepare crop-histories --pipeline …` читает решения из `alignment/selected` и проверяет
их связь с текущим запуском и зафиксированной разбивкой. Для истории используйте
`--histories …/crops`, для парных экспериментов — `--crops …/crops`. Сегментация
по `…/crops/dataset.json` использует исходные RGB и параметры из `prepared/split.json`.
Для сохранённой сессии вне стандартной структуры есть `--alignment-session … --out …`.

`data/dataset_statistics.py` — недоступная Cloud локальная разработка владельца.
Её старая версия из `b5bdb7b8` не переносится. Активный код читает формат сессии,
а не импортирует Python-файл из старого worktree.

Обучение: `prepare augmentations` → `train segmentation`.
Оценка: `benchmark segmentation --evaluate-run …`; TEST указывается явно.
Готовая модель пропускает train. Ни benchmark, ни gallery не должны неявно
запускать обучение. Точные параметры показывает `STAGE TASK --help`.

### SET и LPOSS

Для текущего набора используйте готовые кропы и общие аугментации. Пример для
SET в окружении DINOv2 с локальными весами в `configs/methods.local.json`.

```bash
python -s -B -u -m facade_change workflow train segmentation \
  --dataset ~/Facade_Change_Benchmark/pipeline_full/crops \
  --augmentations ~/Facade_Change_Benchmark/pipeline_full/cd/training/shared/augmentations \
  --coco-background --methods-config configs/methods.local.json \
  --head set --learning-rate 0.0001 --device cuda:0
```

Для контроля замените `set` на `spatial`, сохранив seed, эпохи, размер батча
и шаг обучения. Оба варианта используют замороженный ViT-S/14, 32 токена
в каждой из двух ветвей после каждого блока и MLP ширины 64. Число
обучаемых параметров одинаковое. Линейная голова получает четыре последние
карты. CLS и регистровые токены проходят без преобразования.

Вариант `set` адаптирует [SET, формулы 7–14](https://arxiv.org/abs/2407.18568)
к нашей задаче с пересекающимися классами. FFT по двум пространственным осям,
поправки амплитуды и фазы, затем действительная часть обратного FFT. Сохраняются
все частоты. Вариант `spatial` усредняет две поправки к исходным патчам.
При оценке первая ветвь обоих вариантов нормирует внимание по позициям
отдельно для каждого изображения и токена. Общие критерии — BCE с Dice
на TRAIN и выбор `best.pth` по среднему mIoU фасадов VAL.
Для оценки используйте `workflow benchmark segmentation --evaluate-run DIR`
или укажите этот каталог в `segmenters.dino_semantic.training_run` для S1.

Для `--head maskclip_ft` используйте окружение LPOSS с OpenCLIP и pycocotools.
Передайте через `--methods-config` локальный JSON для S1 с `segmenters.lposs_stock`
и `vocabularies.domain`. Другой вариант — указать `--source-root` с
`ovs_heritage/stock_features.py` и `--checkpoint` с локальными весами CLIP
ViT-B/16 LAION. В этом случае используются стандартные подсказки проекта.
Сохраните `--coco-background` и те же данные. Обучается только матрица
`visual.proj`, исходные значения берутся из CLIP. Текстовые прототипы
фиксированы. Обучение и выбор эпохи выполняются без графа.

К [сравнению S1](2026-10-18-semantic-routes.md) на одном кадре или пакете
можно добавить оба флага независимо.

| Флаг | Дополнительные результаты |
|---|---|
| `--lposs-ft-run DIR` | Исходный MaskCLIP и одна выбранная проекция в двух режимах — MaskCLIP FT без графа, LPOSS FT с графом по признакам DINO |
| `--include-lposs-plus` | Исходный LPOSS с дополнительным пиксельным графом из `configs/stock_lposs_plus.yaml`. Обучение не требуется |

Укажите каталог завершённого обучения, содержащий `best.pth`. Программа сверяет
индекс, разбивку, порядок классов, подсказки и исходные веса. Для обоих
флагов все варианты MaskCLIP и LPOSS работают на одинаковых окнах 512×512
с шагом 384 в исходном разрешении. Граф строится внутри окна. На перекрытиях
усредняются исходные оценки до порога. Сравнение учитывает и валидный фон
COCO, исключает прозрачные и игнорируемые пиксели. Для остальных запусков
S1 этот режим можно выбрать явно через `--coco-background`.

Сравнивайте вклад графа внутри каждой пары. Исходные варианты применяют
softmax с выбором одного класса и порогом уверенности. Обученные варианты
используют независимые сигмоиды с порогом 0,5. Разница между этими группами
включает изменение правила принятия решения. В S1 по-прежнему доступны
только TRAIN и VAL.

## Истории и оценка

`prepare crop-histories` → `prepare history-features` → `prepare history-targets`
сохраняет даты, интервалы, поддержку и происхождение целей. Неизвестная область
не становится отрицательной; annotation-derived переходы не объявляются gold.

Канонический history benchmark и `benchmark crops --crops` выбирают пороги по VAL.
Отдельный архивный эксперимент `benchmark crops --dataset-run` с аугментациями
сохраняет подбор по чистому TRAIN и оценку на VAL без TEST. H0/H1 synthetic,
LOFO, segmenter metrics, supplied-region QA и archive answer metrics имеют
собственные популяции и правила нулевых знаменателей; одно имя F1 их не объединяет.

Для `history-scenarios` режимы `preflight`, `smoke`, `full`, `resume`, `report-only`
принадлежат одному backend. `full` включает обучение и требует его preflight.
Конфигурации полного и reduced опыта задают параметры общего кода.
Существующие публичные config содержат исторические пути: для нового реального
запуска задайте свой явный локальный JSON. Старый config остаётся частью provenance.
`history_scenarios_storage.SharedMapStore` — индекс карт и memmap,
а не второй журнал запусков; lifecycle использует существующий RunStore.

## Агентские сценарии

```bash
python -m facade_change workflow agentic --help
python -m facade_change workflow agentic qa --help
python -m facade_change workflow agentic www --help
python -m facade_change workflow agentic inspection --help
```

Эти команды передают аргументы существующему `agentic.cli`.
Для проверки «нашёл, но не показал» начните с `_expose_archive` и `_condition`:
сопоставьте retrieved IDs, image budget, exposure-записи и фактические message
blocks, затем citations ответа. Найденная запись не подтверждает показ её пикселей.
Inspection использует собственные action/answer schemas и strict fence policy;
общий JSON decoder не исправляет смысл ответа.

`inspection preflight` проверяет входы без inference. `agentic check` проверяет
ресурсы без загрузки моделей, пока не передан `--load-model`.
`workflow --dry-run` показывает dispatch и аргументы без импорта backend;
отсутствующие файлы в таком плане допустимы, готовность проверяет backend.
Последовательный `workflow run --config` не добавлен: рабочие сценарии уже имеют
свои фазовые контракты, а единого проверенного формата передачи результатов нет.

## Добавить метод или датасет

Метод: реализуйте callable-адаптер по `methods/base.py`, зарегистрируйте его в
существующем `methods/registry.py` и задайте options в methods config.
Вход — исходный RGB и geometric support; выход — карта на той же решётке,
`output_kind`, metadata и provenance. Native binary mask не подменяется score.
Проверьте fake/alternate adapter в `test_method_registry.py` и сквозной runner.
Новый метод не копирует подготовку данных, runner или evaluator.

Датасет: сначала выберите задачу и существующий контракт — COCO/semantic,
reviewed RGB crops, augmented H0/H1 или canonical histories. Адаптер переводит
формат в этот контракт, сохраняя sample/building IDs, split, время, геометрию,
метки и происхождение. Для парных экспортов используйте seam
`crop_benchmark.ExportCrops`, для аугментаций — `FrozenCrops`; внешний формат
не должен выдавать себя за существующий kind без необходимых полей и hashes.
Проверки независимого источника/подменяемого input adapter уже есть в
`test_alignment_session.py`, `test_real_gt_metrics.py` и `test_real_robustness_prepare.py`.
Не выдумывайте даты, историю или pixel gold для image-level набора.
Внешние научные датасеты этим рефакторингом не загружались и не валидировались.

## Пять коротких маршрутов чтения

| Вопрос | От стартовой страницы к проверке |
| --- | --- |
| Простой baseline? | README → RGB baseline выше → `hypothesis_benchmark.py` → `test_workflow.py` |
| Новый датасет? | README → «Добавить метод или датасет» → выбранный provider/manifest → contract fixture |
| Метрики и агрегация? | README → строка своего протокола в таблице → evaluator/Macro → его тесты |
| Инструмент нашёл фото, но модель его не видела? | README → «Агентские сценарии» → WWW exposure/message blocks → WWW/inspection regressions |
| Пересечения зданий и будущие наблюдения? | README → D split / R tools → `preparation.py`, `segmentation/data.py`, `agentic/store.py` → leakage и agentic store tests |

## Совместимость и история

Изменён только рекомендуемый вход агентских сценариев:
`python -m facade_change.agentic …` → `python -m facade_change workflow agentic …`.
Старый вход сохранён. `workflow benchmark agentic`, `prepare agentic-index` и
`gallery agentic` остаются совместимыми узкими маршрутами.

Исторические команды, отчёты переноса и проверки от 24 октября находятся
в [исходной редакции документа при bf4f4c4](https://github.com/InsightofSPb/Facade_Change_Benchmark/blob/bf4f4c47e321259a8023812776c21252c006fd27/docs/2026-10-24-main-workflow.md).
Точные старые результаты воспроизводятся на указанном в их provenance commit;
рефакторинг меняет source hashes даже при численном паритете.
[Аудит dev_late](2026-11-17-dev-late-audit.md) фиксирует переносы и измеренные проверки.
