# Facade Change Benchmark

Исследование изменений исторических фасадов: исходные RGB и архивы →
совмещение → карты состояния и изменения → история → ответ с показанными
свидетельствами. Реальные данные, веса и результаты хранятся локально.

## Пять рабочих сценариев

Команды выполняются из корня checkout в существующей среде проекта.
Для новой Cloud-среды зависимости и CPU-проверка: `bash scripts/setup_cloud.sh`.
Исследовательскую среду владельца не переустанавливайте.

1. **Проверить RGB-путь на CPU без данных и весов.** Три процедурных наблюдения,
   настоящий SIFT/SSIM/LZMA, история и HTML:

   ```bash
   python -m facade_change workflow agentic smoke --kind cpu --out runs/cpu-001
   ```

   Для метрик RGB-DIFF/SSIM на подготовленном контролируемом наборе:
   `python -m facade_change workflow benchmark synthetic --dataset-run /absolute/path/to/h0h1-run --methods rgb_diff ssim --out runs/baseline-001`.
   [Подготовка и ожидаемые артефакты](docs/2026-10-24-main-workflow.md#rgb-baseline).

2. **Подготовить данные или обучить сегментацию.**
   `python -m facade_change workflow prepare --help` и
   `python -m facade_change workflow train segmentation --help`.
   [Сравнение четырёх методов и ручной отбор в галерее](#совмещение-фасадов-в-wsl).
   [Метрики и параметры совмещения](docs/2026-10-03_alignment_comparison.md).
   [Данные, split и сегментация](docs/2026-10-24-main-workflow.md#данные-и-сегментация).
   [SET, пространственный контроль, MaskCLIP FT, LPOSS FT и LPOSS+](docs/2026-10-24-main-workflow.md#set-и-lposs).

3. **Сравнить пары и истории.**
   `python -m facade_change workflow benchmark real --help`;
   для сохранённых признаков и экспериментов истории —
   `python -m data_analysis history-scenarios --help`.
   [Истории и оценка](docs/2026-10-24-main-workflow.md#истории-и-оценка).

4. **Проверить агентские инструменты и показ evidence.**
   `python -m facade_change workflow agentic --help` объединяет существующие
   pair, QA, WWW и inspection-команды. Полный офлайн-пример с подставной
   моделью: `python -m facade_change workflow agentic www demo --out runs/www-demo-001`.
   [Инструменты, поиск и ответы](docs/2026-10-24-main-workflow.md#агентские-сценарии).

5. **Построить отчёт по сохранённому запуску.**
   `python -m facade_change workflow gallery --help`.
   Для истории: `python -m facade_change workflow gallery real --run /absolute/path/to/history-run --out runs/report-001`.
   Отчёты и анализ используют явный исходный run.

`facade workflow ...` после установки эквивалентно `python -m facade_change workflow ...`.
`workflow --dry-run STAGE TASK ...` печатает маршрут и аргументы без запуска
backend; проверка данных и моделей выполняется его `check`/`preflight` или
валидацией перед исполнением. Это просмотр команды, не подтверждение готовности.
Большинство команд создают новый каталог `--out`. Для `align-all --prepared`
можно повторно использовать каталог совмещения. Единого `workflow run` нет.

## Совмещение фасадов в WSL

Для каждого ракурса скрипт совмещает более поздние снимки с самым ранним
(`first-anchor`). В галерее можно сравнить результаты SIFT, LoFTR,
SuperPoint + LightGlue и GeoSCD (геометрия VGGT) и выбрать вариант
с помощью [метрик и подсказок](docs/2026-10-03_alignment_comparison.md#как-рассчитывается-подсказка).

### Запуск

Для запуска нужны [среда и веса моделей](docs/2026-10-03_alignment_comparison.md#среда-и-локальные-веса)
и [разбивка по зданиям](docs/2026-10-03_alignment_comparison.md#подготовка-разбивки).
SIFT работает на CPU, остальные методы используют CUDA.

```bash
cd ~/Facade-VAL-CUDA
conda activate facade-geoscd

python -s -m facade_change workflow prepare align-all \
  --prepared ~/Facade_Change_Benchmark/pipeline_full/prepared \
  --setup-matchers --device cuda:0
```

При повторном запуске скрипт использует уже рассчитанные совмещения, если
данные и настройки совпадают.
Чтобы узнать объём работы без запуска моделей, добавьте `--plan-only`.

### Проверка и сохранение

Откройте `comparison.html` по пути из строки `Comparison`. Нажмите
**Go to manual review** и включите фильтр **Pending**.
Проверьте, совпадают ли окна, карнизы и углы по всему фасаду.

- **Confirm** — подтвердить предложенный вариант.
- **Use this** — выбрать другой метод.
- **Exclude pair** — исключить пару, если ни один вариант не подходит.

Нажмите **Export review**. В команде ниже замените путь к JSON на свой.

```bash
python -s -m facade_change workflow prepare align-all \
  --from-run ~/Facade_Change_Benchmark/pipeline_full/alignment/current \
  --review-file /mnt/d/review.json
```

Для нарезки кропов используются только подтверждённые совмещения.

### Результаты

Файлы находятся в `~/Facade_Change_Benchmark/pipeline_full/alignment/`.

| Путь | Содержимое |
|---|---|
| `current/comparison.html` | Галерея совмещений |
| `current/results.csv` | Метрики по парам и методам |
| `selected/review.csv` | Решения по всем парам |
| `selected/` | Подтверждённые совмещения для нарезки кропов |

## Нарезка кропов

Когда в сводке **0 pending**, запустите нарезку в той же среде.

```bash
python -s -u -m facade_change workflow prepare crops-all
```

Для всех дат используется сетка опорного снимка. Размер кропа 224×224,
шаг 192. Сохраняются кропы с покрытием от 80% на каждом отдельном снимке,
включая участки с одним годом наблюдений. Общая площадь пары нужна для
статистики. При следующем запуске скрипт использует готовые кропы.

Команда готовит весь набор и сверяет кропы 51 выбранной пары с полным набором.
Для обоих используются решения полной галереи и одна разбивка по зданиям.
Откройте `pipeline_full/crops/gallery.html` для просмотра историй и масок.
Рядом лежат сводка `summary.json` и таблица пар `pairs.csv`.
[Как устроены данные](docs/2026-10-25_history_features.md).

## Обнаружение изменений

### Обучение базовых моделей

После нарезки подготовьте маски, пары и аугментации для полного набора.
При переходе со старых масок один раз добавьте `--replace-old-labels`.
Это удалит прежние маски и результаты этой очереди. Исходная нарезка сохранится.

```bash
python -s -u -m facade_change workflow train cd-base --prepare-only
```

Скрипт сохранит данные в `pipeline_full/cd/training`, а две таблицы CSV и галерею
масок в `pipeline_full`. В «Эпоху» входят оригиналы TRAIN и две аугментации
каждого кропа. Примеры без пригодной разметки пропускаются.

Чтобы обновить статистику и открыть галерею на готовых данных, выполните

```bash
python -s -u -m facade_change workflow gallery class-balance --open
```

В консоли появятся распределение пар по площади изменений и число зданий
с каждым классом. В галерее выберите диапазон и переместите ползунок,
чтобы наложить маску на оба снимка. Стрелки ← и → переключают пары.

После проверки запустите [обучение](facade_change/cd_dino_variants_and_rscd_finetuning.py)
на тех же данных.

```bash
python -s -u -m facade_change workflow train cd-base
```

На одной GPU последовательно обучатся MSDZip ABS 9×9, Semantic DINOv2
(Linear, CNN, LoRA) и RSCD Facade (с нуля и с весов PSCD для головы).
Для TRAIN скрипт один раз готовит оригинал и две версии каждого кропа
по [общим правилам](docs/2026-10-24-main-workflow.md#обучение-семи-моделей).
На VAL идут только оригиналы. TEST остаётся для итоговой оценки.
В пределах общей видимой области пустая разметка COCO означает, что ни одного
целевого класса нет. Появление и исчезновение класса учитываются как изменения.

В консоли появится прогноз времени. Чтобы продолжить, повторите команду.
Графики, скорость и веса сохраняются в `pipeline_full/cd/training/shared`.
[Параметры и пути к весам](docs/2026-10-24-main-workflow.md#обучение-семи-моделей).

### Обучение на историях

После подготовки данных обучите 22 модели на одной GPU.

```bash
python -s -u -m facade_change workflow train cd-history --with-base
```

Шесть базовых моделей получают аугментации TRAIN. Для 12 классификаторов
и 4 пространственных моделей используются исходные истории без аугментаций.
Для продолжения повторите команду. Готовые признаки DINOv2 и совместимые веса
используются повторно. Для обучения только на историях уберите `--with-base`.

Чтобы разделить обучение на два запуска, сначала обучите 16 моделей историй,
MSDZip ABS и обе RSCD. Затем продолжите с трёх моделей Semantic DINOv2.

```bash
python -s -u -m facade_change workflow train cd-history --with-base --defer-dino
python -s -u -m facade_change workflow train cd-base
```

[Состав очереди и результаты](docs/2026-10-24-main-workflow.md#обучение-на-историях).

После обучения классификаторов проверьте баланс событий TRAIN и VAL.
Команда читает сохранённые прогнозы на CPU и показывает AP обоих классов,
AP постоянного прогноза и число ошибок на VAL.

```bash
python -s -u -m facade_change workflow gallery classifier-balance
```

Графики и галерея для шести порогов площади изменения от 0,5 до 10%.
Команда использует готовые маски и прогнозы классификаторов.

```bash
python -s -u -m facade_change workflow gallery classifier-thresholds --open
```

Чтобы сравнить исходные решения, повторную калибровку и обучение с нуля,
запустите одну команду вместо предыдущей. Она обучит 12 классификаторов
для каждого из шести порогов на GPU и откроет общую галерею.

```bash
python -s -u -m facade_change workflow train classifier-thresholds --open
```

Для продолжения повторите команду. Исходные веса и разметка сохраняются.

Чтобы повторно проверить VAL при доле изменений от 3% до 5% (не включая 5%),
укажите имя готового каталога из `pipeline_full/cd`. Рядом с отчётом появится
`2026-12-29-classifier-thresholds-review.html` с масками обоих лет и цветной
разностью. Веса, прогнозы и пороги сохраняются без пересчёта.

```bash
python -s -u -m facade_change workflow gallery classifier-thresholds --from-run ИМЯ_КАТАЛОГА --open
```

Чтобы выбрать уже обученные классификаторы с порогом площади 5% и записать
сводку VAL по ним и четырём пространственным моделям, выполните

```bash
python -s -u -m facade_change workflow prepare cd-results --apply
```

Команда удаляет пробный прогон `2026-12-28-smoke-epoch` и исходные веса
на 8 пикселях. Исходные прогнозы и все шесть экспериментов сохраняются.
Без `--apply` выводится только план.

### Сравнение методов

Для четырёх вариантов с OpenZL один раз выполните в окружении CD
`python -s -m pip install --only-binary=:all: --no-deps openzl==0.3.0`.

После `cd-base --prepare-only` можно проверить реальную пару VAL без загрузки
нейросетей. Откройте `pipeline_full/cd/2026-12-29-preview.html` и сравните
RGB-DIFF до и после сдвига на 4 пикселя.

```bash
python -s -u -m facade_change workflow benchmark cd-all --preview
```

Перед первой полной очередью подготовьте [веса трёх новых методов](#anomalydino-dinomaly2-b-и-gescf).
Для оценки времени обучения и сравнения на одной GPU выполните

```bash
python -s -u -m facade_change workflow benchmark cd-all --smoke-epoch
```

Для одной короткой эпохи берём до 64 оригиналов TRAIN с двумя готовыми
аугментациями и 32 оригинала VAL. У MSDZip дополнительно ограничен объём
блоков. Для моделей историй берём до 64 и 32 событий без аугментаций.
Для сравнения карт используем по 4 пары кропов и по 2 истории на часть.
TEST остаётся закрытым. Замеры и прогноз сохраняются в
`pipeline_full/cd/2026-12-29-train-val/2026-12-28-smoke-epoch/2026-12-28-pipeline-time.json`.

Для полного обучения и сравнения на `pipeline_full` запустите отдельно

```bash
python -s -u -m facade_change workflow benchmark cd-all --full
```

Полный запуск использует готовые веса основной очереди и дообучает недостающие модели.
В очередь входят парные
методы, включая AnyChange, сравнение PREVIOUS / EARLIEST / HISTORY,
объединение карт и оценка классификаторов и пространственных моделей.
В WSL при стандартных путях полный отчёт и карты сохраняются на D в
`/mnt/d/FacadeResults/pipeline_full/cd/2026-12-29-train-val/2026-12-28-report.html`
и соседних папках. Общие обученные веса остаются в WSL.
Флаг `--full` выбирает большой набор. По умолчанию доступны только TRAIN и VAL.

### Полная сегментация

После CD можно оценить время на небольшой выборке, затем запустить все 26 вариантов.
Обе команды используют TRAIN и VAL. TEST остаётся закрытым.

```bash
python -s -u -m facade_change workflow benchmark seg-all --estimate --setup-workers --setup-mask2former --setup-lposs
python -s -u -m facade_change workflow benchmark seg-all --full --setup-workers --setup-mask2former --setup-lposs
```

При стандартных путях WSL результаты лежат в `/mnt/d/FacadeResults/pipeline_full/segmentation`.
В папке запуска ищите `2026-12-29-seg-time.json` с замерами и прогнозом,
а также `2026-12-29-seg-summary.csv` с результатами. Для продолжения добавьте
к `--full` флаг `--resume-from ИМЯ_ПАПКИ` и сохраните предыдущую папку.
[Как считаются время и метрики](docs/2026-10-24-main-workflow.md#полная-сегментация-и-замер-времени).

### Проверка перед большим запуском

Выполните отдельно из корня репозитория.

```bash
python -s -u -m facade_change workflow benchmark cd-all --audit
python -s -u -m facade_change workflow benchmark seg-all --smoke --setup-mask2former --setup-lposs --setup-workers
```

Первая команда проверяет сохранённые результаты CD без GPU. Вторая проверяет
26 вариантов сегментации на одном снимке VAL. При первом запуске недостающие
исходники и пакеты попадают в отдельный кэш. Флаг `--setup-workers` проверяет
импорты и при необходимости ставит зависимости, включая стороннюю сборку GPU FAISS для RNS.
Для проверки без установки пакетов используйте только `--smoke --setup-sources`.
Недостающие обучаемые модели
проходят одну короткую эпоху на TRAIN. Итоги и причины ошибок находятся в
`pipeline_full/segmentation/*-smoke/2026-12-29-seg-smoke.json`.
После остановки добавьте `--resume-from ИМЯ_ПАПКИ`. Сохраните исходную папку
с весами. Для повтора отдельных методов добавьте, например, `--methods lposs_ft gla_clip`.
Для отдельной проверки MaskCLIP и LPOSS достаточно двух коротких обучений.

```bash
python -s -u -m facade_change workflow benchmark seg-all --smoke --clip-only --setup-lposs
```

Команда проверяет градиенты, загрузку весов и шесть вариантов на одном фото VAL.
Общее сравнение по исходным оценкам сохраняется рядом со штатными метриками.
[Полный VAL, фиксация порогов и повторный расчёт](docs/2026-10-24-main-workflow.md#сравнение-maskclip-и-lposs).

Для проверки обучаемой головы CD на четырёх картах DINOv2 достаточно одной команды.
Она сама подготовит недостающие карты.

```bash
python -s -u -m facade_change workflow benchmark cd-all --smoke-epoch --pairs-only --methods dinov2_learned
```

Для отдельного сравнения MSDZip на синтетических и реальных парах после
`cd-all --full` выполните `python -s -u -m facade_change workflow benchmark cd-all --compare-msdzip`.

### Устойчивость и вклад истории

После `--full` запустите по очереди

```bash
python -s -u -m facade_change workflow benchmark cd-all --select
python -s -u -m facade_change workflow benchmark cd-all --robustness
python -s -u -m facade_change workflow benchmark cd-all --history-analysis
```

Откройте `2026-12-29-study/2026-12-29-study.html` рядом с основным отчётом.
Выбор делается на последних переходах чистого VAL после объединения кропов.
Помехи по умолчанию проверяются на одном переходе каждого здания.
Для всех переходов добавьте `--per-building 0`.
[Правила сравнения и отдельная оценка TEST](docs/2026-10-24-main-workflow.md#последние-переходы-и-устойчивость).

### AnomalyDINO, Dinomaly2-B и GeSCF

После подготовки кропов и `cd-base --prepare-only` один раз скачайте недостающие
веса и исходники. Вторая команда проверяет только новые методы на GPU.

```bash
python -s -u -m facade_change workflow benchmark cd-all --setup-extensions
python -s -u -m facade_change workflow benchmark cd-all --smoke-extensions
```

Для проверки берутся 4 пары TRAIN и 4 VAL. Веса короткого обучения и отчёт
сохраняются отдельно в `pipeline_full/cd/2026-12-29-train-val/2026-12-29-smoke-extensions/`.
В полном запуске методы включены по умолчанию.
[Варианты AnomalyDINO и правила сравнения](docs/2026-10-24-main-workflow.md#anomalydino-dinomaly2-b-и-gescf).

Чтобы добавить AnyChange на тех же восьми парах и открыть поклассовый отчёт, выполните

```bash
python -s -u -m facade_change workflow benchmark cd-all --smoke-extensions --methods anychange
python -s -u -m facade_change workflow gallery cd-diagnostics --smoke-extensions --open
```

Для [диагностики](docs/2026-10-24-main-workflow.md#диагностика-карт-cd) по готовым картам
достаточно второй команды. После полного прогона уберите `--smoke-extensions`.
Отчёт показывает площадь масок, распределение оценок и полноту по классам COCO.

### Выбор парных методов

По умолчанию CD пропускает `geoscd`, `jpegls_abs`, `jpegls_mod256`, `h264_rgb`
и `msdzip_mod256`. Их можно выбрать явно через `--methods`. Для обучения обоих
вариантов MSDZip добавьте `--with-mod256` при первом запуске обучения `cd-base`.
GeoSCD по-прежнему доступен для совмещения снимков.

Для сравнения на готовых кропах 51 пары без обучения выполните

```bash
python -s -u -m facade_change workflow benchmark cd-all --no-training \
  --exclude-methods 'msdzip_*' anychange
```

Откройте HTML-отчёт по пути из строки `Отчёт` в консоли.
В нём собраны сводная таблица и ссылки на галереи.
Команда оставляет пары кропов TRAIN и VAL с опорным снимком и истории от трёх лет.
Пороги выбираются на VAL и фиксируются для TEST. Чтобы дополнить таблицу,
замените `--exclude-methods …` на `--methods geoscd` или другой список.
Флаг `--pairs-only` ограничивает расчёт парами. Повторный запуск использует готовые карты.
[Методы, локальные веса и ограничения](docs/2026-10-24-main-workflow.md#сравнение-методов-cd).

### MSDZip 9×9

Чтобы обучить только MSDZip ABS на уже подготовленных парах RSCD, выполните

```bash
python -s -u -m facade_change workflow train cd-base --msdzip-only
```

Для TRAIN берутся реальные разновременные снимки, оригинал и две общие
аугментации. Потери считаются только на видимых пикселях с меткой 0 по COCO.
В `pipeline_full/cd/training/shared` новые веса записываются в `msdzip-9x9-real`.
Прежние веса в `msdzip-9x9` сохраняются для сравнения.

MSDZip ABS использует независимые блоки 9×9. В основной очереди `cd-base`
каждая из 5 эпох получает новую выборку до 10 млн байт TRAIN. Позиции
распределяются по зданиям, сценариям и кропам. Для выбора лучшей эпохи
по среднему числу бит на байт используются одни и те же позиции VAL
(до 1 млн байт на стабильных по COCO участках). При продолжении обучения
скрипт восстанавливает позиции текущей эпохи по seed и проверяет их SHA-256.

После `train cd-base` или [отдельного обучения](docs/2026-10-24-main-workflow.md#msdzip-9x9)
добавьте карты в общую таблицу.

```bash
python -s -u -m facade_change workflow benchmark cd-all --methods msdzip_abs
```

## Работа с кодом

Начните с [AGENTS.md](AGENTS.md), затем выберите строку
[указателя компонентов](docs/2026-10-24-main-workflow.md).
Полный CPU suite: `python -s -B -m unittest discover -s tests -v`.
CPU fixtures проверяют исполнение и контракты; качество моделей на реальных
зданиях требует отдельного эксперимента.

[Аудит и проверка dev_late](docs/2026-11-17-dev-late-audit.md)
фиксирует исходные SHA, переносы и ограничения. Исторические документы сохраняют
протоколы своих запусков; текущие маршруты выбираются через указатель компонентов.
