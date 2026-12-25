# Реальные пары: просмотр и тест устойчивости к освещению

Для пакета из десяти условий и общих окон C2.5 см. [CD-010](#cd-010).
Для сравнения девяти карт в десяти условиях на одной паре см. [CD-008](#cd-008).
Для девяти карт на каждую пару см. [CD-007](#cd-007).
Для точечной головы см. [CD-006](#cd-006), для взвешенной суммы
см. [CD-005](#cd-005), для среднего четырёх карт
см. [CD-004](#cd-004), для сравнения блоков
DINOv2 см. [CD-003](#cd-003), для одной пары на CPU
см. [CD-002](#cd-002), для матрицы и паспорта X1 —
[CD-001](#cd-001). Разделы 1–6 описывают прежний сценарий с VAL snapshot.

Четыре отдельные команды: `prepare` готовит все доступные реальные VAL-кандидаты
на CPU, `review` добавляет статистику и фильтры по уже подготовленным кропам,
`run` обрабатывает только вручную выбранные пары, `report` считает метрики
по сохранённым картам без запуска моделей. Справка:

```bash
/home/sasha/miniconda3/envs/scd_bench/bin/python -u scripts/real_eval/real_robustness.py --help
```

Этот эксперимент использует **PREVIOUS**. EARLIEST и HISTORY здесь не имитируются
готовыми парными картами; для возмущённой истории потребуется отдельное причинное
прохождение последовательности с самого начала.

## 1. Отдельный checkout, пока исходный GeoSCD работает

Новый worktree позволяет подготовить галерею, не заменяя файлы в каталоге,
из которого выполняется текущий GeoSCD. `git fetch` обновляет ссылки Git;
`git pull`, переключение ветки или сброс исходного checkout для этого не нужны.

```bash
cd /home/sasha/Facade_Change_Benchmark &&
git fetch origin &&
git worktree add --detach /home/sasha/Facade_Change_Benchmark_robustness origin/main
```

Путь worktree должен быть новым. Если он уже создан этим способом, используйте
его, не повторяя `worktree add`. Новый checkout хранит только код; данные и
результаты продолжают использовать абсолютные пути исходного проекта. Среды,
веса и работающие процессы не меняются.

## 2. Подготовить всех кандидатов и открыть галерею

```bash
cd /home/sasha/Facade_Change_Benchmark_robustness

nice -n 10 /home/sasha/miniconda3/envs/scd_bench/bin/python -u scripts/real_eval/real_robustness.py prepare \
  --run /home/sasha/Facade_Change_Benchmark/runs/2026-10-14-temporal-experiment-002 \
  --snapshot /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-temporal-val-snapshot-001 \
  --out /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-prepared-001

cd /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-prepared-001
explorer.exe .
```

В открывшейся папке откройте `gallery.html`. Подготовка:

- берёт все доступные реальные VAL / RGB-DIFF / PREVIOUS пары из фиксированного
  snapshot, а не только 12; TEST не читает;
- восстанавливает GT на прежней геометрии, проверяет исходные RGB и support;
- сохраняет исходные кропы, классы обоих наблюдений, GT-переход, варианты
  экспозиции и тени;
- сохраняет неподготовленные/отказавшие пары с причиной исключения;
- предлагает до 12 положительных пар, по возможности до двух на фасад;
  дополнительные пары выбираются теми же флажками без повторной подготовки.

Нажмите «Выбрать рекомендованные», проверьте пары глазами и измените выбор.
Особенно проверьте геометрию, соответствие размеченных изменений RGB и
сохранность мелких повреждений после возмущения. Нажмите
**«Скачать reviewed_selection.json»** и перенесите скачанный файл в папку
подготовки рядом с `gallery.html` и `manifest.json`. Это можно сделать через
открытый Проводник; Windows-папка загрузок у разных пользователей отличается.

Проверьте, что файл оказался на нужном месте:

```bash
ls -l /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-prepared-001/reviewed_selection.json
```

В JSON сохраняются выбранные `pair_ids`, `reviewed: true` и SHA-256 точного
манифеста. Runner не принимает неподтверждённый выбор, дубликаты, исключённые
пары или выбор от другой галереи. Галерея ничего не запускает на GPU.

## 3. Объём и условия эксперимента

Возмущения фиксированы для всех методов: экспозиция в линейном RGB с множителем
0,75 и мягкая диагональная тень с уменьшением линейной яркости максимум на 35%.
Они меняют позднее RGB,
сохраняя геометрию, support и исходную GT-разметку. Точные параметры записаны
в `manifest.json`; при оценке они заново не подбираются.

| Задача на выбранную пару | Опора | Текущий снимок | Разметка |
|---|---|---|---|
| Исходная реальная пара | Ранний RGB | Поздний RGB | Подготовленный GT-переход |
| Реальная пара + экспозиция | Ранний RGB | Поздний RGB с экспозицией | Тот же GT-переход |
| Реальная пара + тень | Ранний RGB | Поздний RGB с тенью | Тот же GT-переход |
| H0 экспозиция | Поздний RGB | Его вариант с экспозицией | Изменения состояния нет |
| H0 тень | Поздний RGB | Его вариант с тенью | Изменения состояния нет |

В записях реальная ветвь называется `H1`, но выбранная пара может не иметь
положительного GT. Наличие изменений определяется разметкой, а не именем ветви.
Для H0 оценивается вся общая геометрическая поддержка пары: она не сужается
по маскам классов. Участки вне support игнорируются.

По умолчанию запускаются восемь методов: **RGB-DIFF, SSIM, LPIPS, DINOv2,
Semantic DINO, AnyChange, GeoSCD и MSDZip ABS**. Каждый получает все выбранные
пары и оба возмущения. MSDZip MOD256 доступен при явном перечислении в
`--methods`, но не включён в основной набор.

**12 пар = 48 новых сравнений на метод + 12 исходных сравнений.** Исходные
карты переиспользуются при совпадении входов, настроек и происхождения модели;
при отсутствии карты выполняется inference. Для восьми методов это 384 новых
возмущённых сравнения и до 96 исходных, большинство которых уже может быть в
кэше. При увеличении числа пар объём растёт пропорционально. Время CPU-подготовки
и GPU-прогона заранее не обещается; прогресс и фактическое время сохраняются.

## 4. После завершения исходного GeoSCD запустить выбранные пары

Дождитесь завершения `/runs/2026-10-17-geoscd-real-all-001`. Его готовые PREVIOUS
карты подключаются как дополнительный кэш; отказы остаются отказами, а не
нулевыми масками. Проверить последние строки текущего прогона:

```bash
tail -n 30 /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-geoscd-real-all-001.log
```

Затем:

```bash
cd /home/sasha/Facade_Change_Benchmark_robustness
set -o pipefail

/home/sasha/miniconda3/envs/scd_bench/bin/python -u scripts/real_eval/real_robustness.py run \
  --prepared /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-prepared-001 \
  --selection /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-prepared-001/reviewed_selection.json \
  --geoscd-run /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-geoscd-real-all-001 \
  --device cuda:0 \
  --out /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-run-001 \
  2>&1 | tee -a /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-run-001.log
```

Веса, настройки и происхождение берутся из исходного temporal-run. Для ABS
обязательны записанные путь и SHA-256 обученного checkpoint. Новое обучение,
автоматический поиск других весов и скачивание не запускаются. Проверяются
источники модели, веса, выбранные RGB и записи кэша; несоответствие останавливает
соответствующую обработку и сохраняется явно.

Модели загружаются **последовательно**; модель одного метода остаётся загруженной
между его парами. В консоль передаётся worker-log, а при долгой операции каждые
15 секунд печатается время и PID worker. Снимок `nvidia-smi` сохраняется в
`logs/`; чужие процессы не изменяются. Низкая загрузка GPU сама по себе не
означает зависание: сведения о текущем этапе есть в консольном и worker-логах.

```bash
tail -f /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-run-001.log
```

## 5. Продолжение, повтор отказов и сохранение результатов

Для каждого задания сначала атомарно сохраняется `maps/*.npz`, затем запись
`units/*.json`. Все попытки сохраняются в `attempts/`, события — в
`events.jsonl`. `progress.json`, `run.json` и `summary.json` содержат счётчики и
статус. Ошибочная пара не получает искусственную нулевую карту.

Только известная ошибка GeoSCD
`No finite valid SAM correspondence similarities` разрешает продолжить
следующую пару с сохранением исправного worker. Иные ошибки инициализации или
inference прекращают текущий метод; остальные методы обрабатываются отдельно.

Ctrl+C сохраняет готовые карты. Продолжение с теми же входами:

```bash
cd /home/sasha/Facade_Change_Benchmark_robustness
set -o pipefail

/home/sasha/miniconda3/envs/scd_bench/bin/python -u scripts/real_eval/real_robustness.py run \
  --prepared /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-prepared-001 \
  --selection /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-prepared-001/reviewed_selection.json \
  --geoscd-run /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-geoscd-real-all-001 \
  --device cuda:0 \
  --out /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-run-001 \
  --resume \
  2>&1 | tee -a /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-run-001.log
```

Добавление `--retry-failed` к этой команде повторяет также сохранённые отказы.
Обычный `--resume` пропускает и готовые задания, и уже записанные отказы.
Незавершённые задания без готового маркера выполняются заново. Повтор не меняет
предыдущие записи попыток.

Resume проверяет хеши выбора, манифеста, подготовленных данных, исходного кэша,
весов и относящегося к inference кода. Изменённый выбор, новые условия, иной
checkpoint или изменённый код требуют нового output-каталога. Не обновляйте
worktree во время прогона. Оставьте исходный GeoSCD-кэш неизменным после старта.

## 6. Посчитать таблицы без новых inference и калибровки

```bash
cd /home/sasha/Facade_Change_Benchmark_robustness

/home/sasha/miniconda3/envs/scd_bench/bin/python -u scripts/real_eval/real_robustness.py report \
  --run /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-run-001 \
  --out /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-report-001
```

По умолчанию используются ранее сохранённые пороги **synthetic VAL H0 1% и 5%**
для PREVIOUS. Это целевые FPR на исходной калибровке, а не обещание FPR 1%/5%
на возмущённых реальных снимках. AnyChange и GeoSCD сохраняют авторские бинарные
маски. Новые пороги по выбранным 12 парам или их возмущениям не подбираются.

Можно построить отдельный отчёт с **уже существующими** real-LOFO порогами,
полученными на невозмущённых данных тем же протоколом GT. Для отчёта из
[инструкции реальных метрик](2026-10-17_real_eval_tools.md):

```bash
/home/sasha/miniconda3/envs/scd_bench/bin/python -u scripts/real_eval/real_robustness.py report \
  --run /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-run-001 \
  --calibration-run /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-calibration-all-003 \
  --out /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-report-lofo-001
```

Эта команда требует, чтобы указанный calibration-run уже существовал; она не
создаёт его и не обучает пороги заново. Для каждого оцениваемого фасада берётся
сохранённый порог, подобранный без этого фасада. Отчёты с synthetic и real-LOFO
калибровкой сохраняются отдельно.

Смотрите `summary.json`, `aggregate.csv`, `deltas.csv`, `class_aggregate.csv`,
`coverage.csv` и `report.html`. CSV содержат доли; HTML показывает проценты.
Есть исходные/возмущённые результаты, H0 FPR, P/R/F1/IoU, TP/FP/FN/TN,
отмеченная площадь, классовые срезы и доступные сочетания с ABS. Сравнения с
добавкой пересчитывают исходный метод на том же покрытии. Пропуски карт,
отказы и отсутствие подходящего порога видны в покрытии.

## Статистика и фильтры для уже подготовленных кропов

Если `prepare` уже завершён, обновлённый просмотр создаётся отдельной CPU-командой.
Она читает сохранённые NPZ и разметку, не запускает совмещение или модели и не
меняет исходный манифест, кропы, выбор или результаты inference:

```bash
cd /home/sasha/Facade_Change_Benchmark_robustness &&
nice -n 10 /home/sasha/miniconda3/envs/scd_bench/bin/python -u \
  scripts/real_eval/real_robustness.py review \
  --prepared /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-prepared-001 \
  --out /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-review-001
```

Откройте новый `gallery.html`. В начале страницы — число пар и фасадов для
порогов 0/1/5/10/15/20/30/50%, затем фильтры и карточки. Произвольный минимальный
процент задаётся от 0 до 100. Есть фильтры фасада, класса, знаменателя и покрытия.
«Выбрать рекомендованные» заново выбирает до 12 положительных пар среди видимых,
не более двух на фасад, с приоритетом разнообразия классов, дат и областей.
Изменение фильтра сохраняет ранее отмеченные пары; скрытый выбор явно посчитан.

Обозначения:

- **От известной области:** число пикселей с изменившимся набором классов,
  делённое на число оцениваемых пикселей с известной разметкой обеих дат.
- **От всего кропа:** тот же числитель, делённый на полную площадь кропа.
  Это доля размеченных изменений; при неполной разметке она не описывает
  все истинные изменения на кропе.
- **Покрытие:** известная область / весь кроп. Например, 19 изменившихся из
  9102 известных пикселей кропа 512×512 — это 0,209% известной области,
  0,007% кропа и 3,47% покрытия.
- При выборе **отдельного класса** числитель — изменение принадлежности этому
  классу; известная область — объединение его масок обеих дат внутри известного
  GT. Покрытие тогда относится именно к этой области класса. Отсутствующий класс
  или полностью неизвестный GT не проходят числовой фильтр даже при пороге 0%.
- В общей маске красный означает изменение набора классов. Для выбранного класса
  зелёный — появление метки, пурпурный — исчезновение. Серая штриховка — неизвестный
  или игнорируемый GT. Появление/исчезновение метки само по себе не доказывает
  повреждение/ремонт: это переход в семантической разметке после совмещения.

Сохранены `statistics.json`, `pair_statistics.csv`, `class_statistics.csv`,
`threshold_statistics.csv` и `run.json`. Проценты в этих CSV лежат в диапазоне
0–100; пустой знаменатель даёт пустое поле, а не ложный ноль. Статистика описывает
каждую пару; перекрывающиеся кропы не являются независимыми наблюдениями.

Новый просмотр ссылается на изображения в исходном каталоге `prepared`, поэтому
держите оба каталога на прежних местах. Скачанный `reviewed_selection.json`
привязан к **исходному** манифесту. Для команды `run --prepared` оставьте путь
`...real-robustness-prepared-001`, а `--selection` укажите на новый скачанный файл.
Это выбор диагностических примеров по GT, а не репрезентативная оценка качества.

## Интерпретация

- Научная единица — фасад. Кадры усредняются внутри фасада, затем фасады имеют
  равный вес. Пиксельные счётчики приводятся отдельно от макрометрик.
- Все аннотированные классы сохраняются; нет скрытого исключения неба или
  конкретного повреждения. Неаннотированный пиксель не превращается в здоровый
  фон. GT реальной ветви — изменение набора аннотированных классов на общей
  известной поддержке после совмещения, с указанным допуском границ.
- Визуальный выбор помогает отсеять очевидные проблемы совмещения, но не
  превращает разность двух семантических масок в независимую экспертную разметку
  всех визуальных изменений. Классовые срезы оценивают локализацию изменения
  в областях класса, а не умение change-метода назвать этот класс.
- Выбор по видимым изменениям и GT обогащает диагностическую выборку. Это
  **exploratory VAL robustness**, не независимый TEST и не оценка частоты
  повреждений на всех фасадах. H0 с искусственным освещением проверяет заданное
  возмущение, а не все реальные изменения погоды, ракурса или окклюзий.
- RGB остаётся uint8 на прежней сетке. GT, выбор пользователя и маски условий
  не передаются модели; scorer получает только reference RGB, source RGB и
  геометрическую поддержку.

CPU-проверки: `python -m unittest tests.test_real_robustness_prepare
tests.test_real_robustness_run tests.test_real_robustness_report -v`. Тесты runner включают настоящий RGB-worker
без GPU и подмены тяжёлых моделей для проверки оркестрации. Качество нейросетей
на реальных данных подтверждается только запуском владельца.

<a id="cd-003"></a>
## CD-003 · Четыре блока замороженного DINOv2 ViT-S/14

Запускайте из корня `dev_late_cd_003` в среде проекта с CPU PyTorch. Каждый
`--out` должен быть новым и отдельным от входов. Для повтора обновите номера
каталогов во всех командах. Продолжайте только при статусе `completed`.

### Небольшая проверка на CPU

```bash
python -s -B -m scripts.real_eval.real_robustness controls --synthetic \
  --out runs/2026-12-17-cd-003-controls-001
python -s -B -m scripts.real_eval.real_robustness compare-layers \
  --controls-run runs/2026-12-17-cd-003-controls-001 \
  --out runs/2026-12-17-cd-003-layers-001
```

В Cloud проверен только **детерминированный заменитель** (`substitute=true`).
Он повторяет средние RGB нормализованных патчей до 384 каналов и применяет
12 блоков `tanh` и финальный LayerNorm без обучаемых параметров. Команда
`compare-layers` сверяет SHA-256 сохранённых RGB-DIFF и SSIM с первым запуском,
проверяет RGB, поддержку и маски, берёт готовые счётчики и добавляет AP
по сохранённым картам. Пути в `summary.json → baselines` отсчитываются от
`baseline_run`. Сравнение не меняет входной запуск.

Индексы блоков заданы заранее. Адаптер проверяет 12 разных блоков, порядок
их вызовов и сетку. За один проход каждого снимка через неизменённый
`DINOv2Scorer.__call__` он сохраняет выходы выбранных блоков после общей
финальной нормализации, исключая CLS и регистры. На вход поступают только
исходные RGB uint8 и геометрическая поддержка G. Для матрицы 32×48 отражение
добавляет по 5 строк и 4 столбца с каждой стороны. На сетке 3×4 вычисляется
`(1 − cosine_similarity) / 2`. Билинейная интерполяция до 42×56, обрезка
и маска G возвращают исходные координаты и NaN вне G.

**Калибровка заменителя.** Каждый порог фиксируется один раз на отдельном
чистом H0 VAL при бюджете FPR 5%. Всегда применяется строгое `score > threshold`.
Точные значения, достигнутый `h0_pixel_fpr` и `source_unit_ids` есть в
`thresholds.json`. Здесь приведены округлённые значения для CPU PyTorch 2.5.1.

| Индекс | Глубина | Доля | Порог | FP / стабильные | FPR |
|---|---|---|---|---|---|
| 2 | 3/12 | 0,25 | 2,850988e−8 | 74/1499 | 4,94% |
| 5 | 6/12 | 0,50 | 2,096806e−7 | 74/1499 | 4,94% |
| 8 | 9/12 | 0,75 | 1,479473e−7 | 74/1499 | 4,94% |
| 11 | 12/12 | 1,00 | 2,169031e−7 | 74/1499 | 4,94% |

**Проверка подсчёта на синтетическом TRAIN.** Диапазоны охватывают четыре
карты заменителя для каждого случая. H0 сохраняет сцену, H1 меняет 107 пикселей,
включая малый участок 2×2. У H0 нет положительных пикселей, поэтому AP и
полнота на малом участке не определены. Пороги близки к погрешности float32.
При сдвиге все стабильные пиксели отмечены ошибочно, хотя полнота на малом
участке равна единице. Эти результаты непригодны для выбора блока DINOv2.

| Сцена | Условие | FP / стабильные | FPR | Полнота 2×2 | AP |
|---|---|---|---|---|---|
| H0 | без искажений | 0–715 / 1499 | 0–47,70% | — | — |
| H0 | +1 px по X | 1467 / 1467 | 100% | — | — |
| H0 | тень | 1376–1387 / 1499 | 91,79–92,53% | — | — |
| H1 | без искажений | 1065–1164 / 1392 | 76,51–83,62% | 4/4 | 0,3193–0,5838 |
| H1 | +1 px по X | 1360 / 1360 | 100% | 4/4 | 0,0409–0,0432 |
| H1 | тень | 1256–1280 / 1392 | 90,23–91,95% | 4/4 | 0,2638–0,3361 |

В `per_pair.csv` и `summary.json → per_pair` есть 24 строки с `fp`,
`negative_pixels`, `fpr`, `recall_small`, `average_precision` и потерями
`lost_geometric_pixels` / `lost_valid_pixels`. Потери делают метрики
недоступными при сохранении исходной области оценки. В `maps/` и `units/`
сохранены 24 результата и 4 калибровочных, включая карты, маски, сетку,
отступы и ID. `extraction_id` связывает четыре строки с одной записью времени
в `summary.json → extractions`. Вместе с VAL получаются 7 пар условий и 14
проходов. `run.json` и `experiment_contract.json` фиксируют ID, статус,
конфигурацию, хеши кода, входов и артефактов, а для локальной модели также
дерево исходников и SHA-256 checkpoint.

Для совместной домашней проверки CD-003–CD-006 используйте
[один запуск на одной паре](#cd-006-home).

<a id="cd-004"></a>
## CD-004 · Среднее четырёх карт DINOv2

В ветке `dev_late_cd_004` флаг `--include-mean` добавляет к [CD-003](#cd-003)
вариант `mean_2_5_8_11`. Без флага остаются четыре блока. Для каждой пары
сначала сверяется блок 11 с эталоном `DINOv2Scorer.__call__`. Затем на исходной
сетке складываются непрерывные карты 2, 5, 8, 11 в указанном порядке в
`float64`. Сумма делится на 4 и сохраняется в `float32` с NaN вне G.

Для всех входов должны совпадать пара, условие, RGB, геометрия, сетка и
`extraction_id`. Пропуск на G делает среднее недоступным для всей пары.
При неполной карте в оценке см. `status=unavailable` и `reason` в отчёте,
а при ошибке входов или калибровки проверьте `run.json` и `events.jsonl`.
Частичных средних и подстановки нулей нет.

### Воспроизведение на CPU

Выполните из корня checkout в среде проекта. Все выходные каталоги должны
быть новыми. Для сравнения обе команды используют один запуск контролей.

```bash
python -s -B -m scripts.real_eval.real_robustness controls --synthetic --out runs/2026-12-17-cd-004-controls-001
python -s -B -m scripts.real_eval.real_robustness compare-layers --controls-run runs/2026-12-17-cd-004-controls-001 --out runs/2026-12-17-cd-004-default-001
python -s -B -m scripts.real_eval.real_robustness compare-layers --include-mean --controls-run runs/2026-12-17-cd-004-controls-001 --out runs/2026-12-17-cd-004-mean-001
```

В `summary.json → layers` остаются четыре блока. В `per_pair.csv` и
`summary.json → per_pair` с флагом есть 30 строк для пяти вариантов,
а в `thresholds.json` пять независимых порогов. Дополнительная запись
в `units/` содержит `input_unit_ids` в порядке `input_blocks`, веса по 0,25,
`input_sha256`, `scores_sha256`, `support_sha256` и время `aggregation_seconds`.
Хеши массивов считаются по байтам в порядке C. Общая стоимость извлечения
учтена один раз в `summary.json → extractions`. В `run.json → environment`
смотрите `torch_version` и `torch_cpu_capability`.

**Результат в Cloud на детерминированном заменителе** с PyTorch 2.5.1+cpu,
AVX512. Оба режима выполнили 7 извлечений и 14 проходов. Четыре исходных
порога и все 28 исходных карт совпали. С флагом сохранены 30 оценочных и
5 калибровочных карт. На всех семи случаях максимальная ошибка блока 11
и ошибка восстановления среднего из сохранённых карт равны нулю.
Для среднего чистый H0 VAL дал порог `1.3000503429339005e-7` и 74/1499 FP
(4,94% при бюджете 5%). Строгое `score > threshold` с тем же порогом
применено ко всем шести случаям TRAIN.

| Сцена | Условие | FP / стабильные | FPR | Полнота 2×2 | AP среднего |
|---|---|---|---|---|---|
| H0 | без искажений | 0 / 1499 | 0% | — | — |
| H0 | +1 px по X | 1467 / 1467 | 100% | — | — |
| H0 | тень | 1376 / 1499 | 91,79% | — | — |
| H1 | без искажений | 1065 / 1392 | 76,51% | 4/4 | 0,5025 |
| H1 | +1 px по X | 1360 / 1360 | 100% | 4/4 | 0,0424 |
| H1 | тень | 1269 / 1392 | 91,16% | 4/4 | 0,2861 |

Прочерк означает отсутствие положительных пикселей. Пороги вблизи нуля
зависят от округлений в ядрах CPU. Сверяйте исходные блоки в одной среде
на одинаковых входах. Числа заменителя служат для проверки расчёта и
не позволяют выбирать слои настоящего DINOv2.

<a id="cd-005"></a>
## CD-005 · Фиксированная взвешенная сумма четырёх карт

В `dev_late_cd_005` параметр `--layer-weights W2 W5 W8 W11` задаёт один
диагностический вектор на весь запуск. Он автоматически включает обычное
среднее [CD-004](#cd-004). Без обоих параметров сохраняются четыре блока,
с одним `--include-mean` добавляется только среднее.

Нужны четыре конечных неотрицательных числа в порядке 2, 5, 8, 11.
Абсолютный допуск для суммы относительно 1 равен `1e-12`. Повторное
задание вектора и неверные значения отклоняются до расчёта карт.
Веса сохраняются без нормализации. В `config.weighted` записаны порядок,
точные значения, источник `user_supplied`, назначение `fixed_diagnostic`
и SHA-256 спецификации. Хеш входит в ID результата, первые 16 знаков
различают варианты в отчёте. Подбора весов здесь нет. Для обучаемых
весов потребуется отдельная процедура на TRAIN.

### Синтетический пример C1.0 на CPU

Выполните из корня checkout в подготовленной среде. Используйте новые
выходные каталоги и при повторе замените номера во всех путях.

```bash
python -s -B -m scripts.real_eval.real_robustness controls --synthetic --out runs/2026-12-17-cd-005-controls-001
python -s -B -m scripts.real_eval.real_robustness compare-layers --controls-run runs/2026-12-17-cd-005-controls-001 --include-mean --layer-weights 0.125 0.125 0.25 0.5 --out runs/2026-12-17-cd-005-weights-001
```

Ожидается `completed` и `substitute=true`. Семь общих извлечений дают
14 проходов. В `maps/` и `units/` будет по 42 файла. Из них 6 относятся к
чистому синтетическому H0 VAL, ещё 36 к H0/H1 TRAIN без искажений, со
сдвигом +1 px и с тенью. В `thresholds.json` у каждого варианта свой
порог при бюджете FPR 5%. Сравнение строгое `score > threshold`. Один
порог применяется ко всем шести оценочным случаям данного варианта.

В `per_pair.csv` и `summary.json → per_pair` смотрите `fp`, `negative_pixels`,
`fpr`, `recall_small` и `average_precision`. AP учитывает одинаковые
оценки одной группой. Для H0 AP и полнота на малом изменении не определены.
Взвешенная строка `weighted_2_5_8_11_5ecec1d789c052ed` содержит четыре
`input_unit_ids`, хеши исходных NPZ и карт (`input_artifact_sha256`,
`input_scores_sha256`), `weights`, `scores_sha256`, `support_sha256`,
`torch_cpu_capability` и `aggregation_seconds`. Время извлечения берётся
один раз по `extraction_id`. Сверяйте 35 исходных карт и пять порогов
с обычным средним в той же среде. Числа около нуля зависят от ядер CPU.
Результаты заменителя не используются для ранжирования слоёв.

Для каждой пары сначала проверяется блок 11. Затем на исходной сетке
сверяются ID, геометрия, RGB и покрытие всех четырёх карт. Даже при нулевом
весе блока или игнорируемой метке пропуск на G исключает обе сводные карты.
Для оценочного случая это `unavailable` с причиной и общий статус
`completed_with_failures`. Неполная калибровка приводит к `failed`.
Взвешенные произведения и сумма вычисляются по порядку в `float64`,
результат однократно приводится к `float32`. Вне G сохраняется NaN.

<a id="cd-006"></a>
## CD-006 · Точечная голова для четырёх карт изменения

Флаг `--layer-head diagnostic` сохраняет четыре блока и их обычное среднее,
затем добавляет карту `head_2_5_8_11_669114e4a9050e48`. Взвешенная сумма
появляется только при явном `--layer-weights`. Повтор флага или неизвестный
режим отклоняется до расчёта. Без флага головы действуют команды CD-003–CD-005.

В каждой точке входом служат четыре непрерывные оценки блоков 2, 5, 8, 11.
Две свёртки 1×1 со смещениями (4 → 2 → 1), ReLU после первой и одна сигмоида
после второй используют 13 параметров `float32` на CPU. Метод `logits`
возвращает вход сигмоиды. Модуль допускает вычисление градиентов. В этом
опыте параметры заданы заранее и остаются неизменными. Пространственные
соседи, история, разметка и дополнительные вызовы модели голове не нужны.

В `run.json → config.head` и `experiment_contract.json` записаны матрицы,
смещения, версия архитектуры, порядок блоков, точность и назначение
`fixed_diagnostic`. Для `parameter_sha256` значения записываются в порядке
сортировки имён параметров, внутри массива по строкам в little-endian float32.
Хеш всей спецификации `head_spec_sha256` определяет вариант и ID карты.
В записи карты есть `input_unit_ids`, `input_artifact_sha256`,
`input_scores_sha256`, `support_sha256`, `scores_sha256`, `torch_cpu_capability`
и отдельное время проверки и вычисления головы `head_seconds`. Общее время
извлечения учитывайте один раз по `extraction_id`.

### Офлайн-проверка C1.0 на CPU

Из корня `dev_late_cd_006` в готовой среде выполните следующие команды.
При повторе увеличьте номер во всех путях. Сохраняйте предыдущие каталоги.

```bash
python -s -B -m scripts.real_eval.real_robustness controls --synthetic \
  --out runs/2026-12-18-cd-006-controls-001
python -s -B -m scripts.real_eval.real_robustness compare-layers \
  --controls-run runs/2026-12-18-cd-006-controls-001 \
  --layer-weights 0.125 0.125 0.25 0.5 --layer-head diagnostic \
  --out runs/2026-12-18-cd-006-head-001
```

Ожидается `completed` и `substitute=true` у второго запуска. Семь извлечений
дают 14 проходов заменителя и 49 файлов в каждом из `maps/` и `units/`.
Семь карт относятся к отдельному чистому H0 VAL, 42 строки в `per_pair.csv`
и `summary.json → per_pair` относятся к H0/H1 TRAIN в условиях `shift_0`,
`shift_1` и `shadow`. Без вектора весов получается 6 + 36 карт.

Сначала сверяется блок 11 с эталоном. Обе маски конечных значений должны
совпасть с непустой геометрической опорой G, максимальная ошибка ≤ `1e-6`.
Для четырёх входов нужны общие RGB, пара, условие, извлечение, сетка и отступы.
Даже на игнорируемом пикселе внутри G пропуск делает объединение недоступным
(`unavailable`, итог `completed_with_failures`). Провал сверки блока 11 или
неполная калибровка останавливает запуск с `failed`. Вне G голова получает
нули в копии входов, на выходе вне G сохраняется NaN.

Для независимой сверки восстановите каждую карту из четырёх сохранённых
блоков в `float64` с абсолютным допуском `1e-6` на G. Для
`z = 2 max(0, x11 − x2) − max(0, x5 + x8 − 0.5) − 0.75` ожидается
`1 / (1 + exp(−z))`. Для метрик используйте сохранённые `float32`.
В `thresholds.json` у головы свой минимальный допустимый порог на чистом
синтетическом H0 VAL при FPR ≤ 5%. Одинаковые оценки могут оставить часть
бюджета неиспользованной. Одно правило `score > threshold` применяется ко
всем шести условиям. Поле `aggregation` описывает усреднение FPR по фасадам,
`map_aggregation` равно `pointwise_head`. Сверяйте FP и FPR на стабильных
пикселях, полноту на участке 2×2 и AP по группам равных оценок. При отсутствии
положительных пикселей AP и полнота на малом изменении не определены.

Для сравнения с точным родителем на том же CPU в Cloud используются соседние
рабочие деревья `cd005` и `cd006`. С тем же каталогом входов должны совпасть
побайтно 42 исходных NPZ и по содержимому первые шесть записей порогов.
На других ядрах CPU возможны отличия в порогах около нуля.

```bash
(
  set -e
  cd ../cd005
  test "$(git rev-parse HEAD)" = a55e9edae6a5b3fbdb4d711c5efccb82e52abb57
  test -z "$(git status --porcelain)"
  python -s -B -m scripts.real_eval.real_robustness compare-layers \
    --controls-run ../cd006/runs/2026-12-18-cd-006-controls-001 \
    --layer-weights 0.125 0.125 0.25 0.5 \
    --out ../cd006/runs/2026-12-18-cd-006-parent-001
)
PYTHONPATH=tests python -s -B -m unittest -v \
  tests.test_real_robustness_run.LayerRunTests \
  tests.test_methods_dino_rscd.DinoLayerTests \
  tests.test_real_gt_calibration.RealCalibrationPureTests.test_average_precision_uses_tie_blocks_and_ignores_input_order
```

Синтетическая матрица проверяет корректность вычислений. По ней нельзя
судить о полезности параметров, объединении признаков или приросте качества
на реальных фасадах. Для будущего обучения нужны отдельные здания TRAIN.
Конфигурация и пороги выбираются на VAL. Совместимость с реальной моделью
и качество на реальных данных ожидают отдельной проверки.

<a id="cd-004-home"></a>
<a id="cd-005-home"></a>
<a id="cd-006-home"></a>
### Одна домашняя проверка CD-003–CD-006 на VAL / PREVIOUS

**Ожидает отдельного разрешения.** В Cloud проверена только имитация
локального маршрута на процедурной паре. Реальные веса и кадры, реальный
X1, TEST и полная матрица Python 3.9 и 3.12 здесь не проверялись.
Полную матрицу оставьте для интеграции. Для воспроизведения предыдущей
версии сохранена [команда CD-005](https://github.com/InsightofSPb/Facade_Change_Benchmark/blob/a55e9edae6a5b3fbdb4d711c5efccb82e52abb57/docs/2026-10-17_real_robustness.md#cd-005-home).

Дома из корня `dev_late_cd_006` укажите в `pair_run` уже завершённый
[`score-pair`](#cd-002) с проверенной локальной парой из раздела 2.
Сверьте разрешённые исходники и checkpoint с путями из `configs/methods.example.json`.
При отсутствии файлов, несовпадении ID, выбора, манифеста или входов
остановитесь. Для повтора нужен новый `out`.

За два прохода модель даёт четыре карты и эталон. В `parity` маски конечных
значений блока 11 и эталона должны точно совпадать с непустой G.
Максимальная абсолютная ошибка относительно карты из `x_norm_patchtokens`
должна быть не выше `1e-6`. Допуск оставляет около восьми машинных эпсилон
float32 на шкале [0, 1] для округлений косинуса и интерполяции.
**При провале сверки остановитесь.** Смотрите `final_layer_parity`
в `events.jsonl`. Сводные карты этой пары не вычисляются.

Команда ниже проверяет все три сводные карты по сохранённым файлам без
повторного обращения к модели. Она записывает новый `*-readback.json`
рядом с каталогом запуска.

```bash
(
set -e
read -r -p 'Проверенный pair_id из reviewed_selection.json: ' VAL_PAIR_ID
pair_run=runs/2026-12-17-cd-003-home-rgb-001
out=runs/2026-12-18-cd-006-home-head-001
python -s -B -m scripts.real_eval.real_robustness compare-layers \
  --pair-run "$pair_run" --pair-id "${VAL_PAIR_ID:?Нужен проверенный ID пары}" \
  --layer-weights 0.125 0.125 0.25 0.5 --layer-head diagnostic \
  --source-root /home/sasha/Semantic_Change_Detection_Comparison/benchmark/sources/dinov2 \
  --checkpoint-path /home/sasha/Semantic_Change_Detection_Comparison/competitors_model_weights/dinov2_vits14_pretrain.pth \
  --out "$out"
python -s -B - "$out" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
s = json.loads((root / "summary.json").read_text())
contract = json.loads((root / "experiment_contract.json").read_text())
assert s["status"] == "completed" and s["mode"] == "local" and not s["substitute"]
p, = s["parity"]
assert p["passed"] and p["max_abs_error"] <= 1e-6 and p["geometric_pixels"] > 0
counts = ("shared_pixels", "reference_pixels", "layer_pixels")
assert all(p[k] == p["geometric_pixels"] for k in counts)
extraction, = s["extractions"]
assert extraction["backbone_passes"] == 2
*blocks, mean, weighted, head = s["per_pair"]
assert [b["block_index"] for b in blocks] == [2, 5, 8, 11]
assert mean["variant"] == "mean_2_5_8_11" and mean["pair_id"] == p["pair_id"]
assert mean["input_unit_ids"] == [b["unit_id"] for b in blocks]
assert weighted["input_unit_ids"] == mean["input_unit_ids"]
assert weighted["input_artifact_sha256"] == [b["artifact_sha256"] for b in blocks]
assert weighted["weights"] == [0.125, 0.125, 0.25, 0.5]
assert all(weighted[k] == v for k, v in contract["config"]["weighted"].items())
assert weighted["extraction_id"] == extraction["extraction_id"]
assert head["input_unit_ids"] == mean["input_unit_ids"]
assert head["input_artifact_sha256"] == weighted["input_artifact_sha256"]
assert all(head[k] == v for k, v in contract["config"]["head"].items())
assert head["purpose"] == "fixed_diagnostic" and not (root / "thresholds.json").exists()
maps = []
for row in s["per_pair"]:
    keys = ("pair_id", "condition", "input_sha256", "extraction_id")
    assert all(row[k] == mean[k] for k in keys)
    path = root / row["artifact_path"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["artifact_sha256"]
    with np.load(path) as data:
        assert row["threshold"] is None and "prediction" not in data
        assert not {"tp", "fp", "tn", "fn", "fpr", "operator"}.intersection(row)
        if not maps:
            g = data["support"]
        a = data["scores"]
        assert np.array_equal(data["support"], g) and np.array_equal(np.isfinite(a), g)
        assert a.dtype == np.float32 and np.isnan(a[~g]).all()
        maps.append(a)
assert int(g.sum()) == p["geometric_pixels"]
expected = np.mean(maps[:4], axis=0, dtype=np.float64).astype(np.float32)
error = float(np.max(np.abs(expected[g] - maps[4][g])))
a, b, c, d = np.asarray(maps[:4], dtype=np.float64)
reference = ((a + b + 2 * c + 4 * d) / 8).astype(np.float32)
weighted_error = float(np.max(np.abs(reference[g] - maps[5][g])))
z = 2 * np.maximum(0, d - a) - np.maximum(0, b + c - .5) - .75
head_error = float(np.max(np.abs(1 / (1 + np.exp(-z[g])) - maps[6][g])))
assert head["input_scores_sha256"] == [hashlib.sha256(x.tobytes()).hexdigest() for x in maps[:4]]
assert hashlib.sha256(maps[6].tobytes()).hexdigest() == head["scores_sha256"]
assert head["support_sha256"] == weighted["support_sha256"]
assert hashlib.sha256(maps[5].tobytes()).hexdigest() == weighted["scores_sha256"]
assert hashlib.sha256(g.tobytes()).hexdigest() == weighted["support_sha256"]
report = dict(pair_id=p["pair_id"], run_id=s["run_id"],
              checkpoint_sha256=contract["model"]["checkpoint"]["sha256"],
              shared_pixels=p["shared_pixels"], geometric_pixels=int(g.sum()),
              parity_max_abs_error=p["max_abs_error"], mean_max_abs_error=error,
              weight_spec_sha256=weighted["weight_spec_sha256"],
              weighted_max_abs_error=weighted_error, parameter_sha256=head["parameter_sha256"],
              head_max_abs_error=head_error)
print(json.dumps(report, indent=2))
with root.with_name(root.name + "-readback.json").open("x") as stream:
    json.dump(report, stream, indent=2)
assert error == weighted_error == 0.0 and head_error <= 1e-6
PY
)
```

Для среднего и взвешенной суммы ожидается нулевая ошибка после приведения
к `float32`, для головы допускается `1e-6`. При превышении допуска,
неполном покрытии или статусе, отличном от
`completed`, остановите интерпретацию. Для реальной пары допустимы
непрерывные карты, покрытие и AP при наличии положительной разметки.
Видимость неизвестна. Пороги с синтетики не переносятся, бинарные
прогнозы и матрица ошибок для реальной пары не формируются.

<a id="cd-007"></a>
## CD-007 · Девять непрерывных карт для каждой проверенной пары VAL

`score-pairs` запускает на CPU [`score-pair`](#cd-002) и затем
[`compare-layers`](#cd-006) с фактическим каталогом первого запуска и тем
же ID. Команда `run` и настройки одиночных команд сохраняются.

### Проверка в Cloud

Из корня проекта в подготовленной среде выполните целевой набор.

```bash
python -s -B -m unittest -v \
  tests.test_real_robustness_run.BatchPairTests \
  tests.test_real_robustness_run.LayerRunTests.test_mocked_local_head_with_weighted_control \
  tests.test_real_robustness_run.LayerRunTests.test_head_cli_shared_extraction_frozen_threshold_and_saved_maps
```

**Только имитация (mocked).** Две сгенерированные пары и детерминированная
подмена загрузки модели позволяют сопоставить 18 карт с двумя независимыми
цепочками и проверить четыре вызова модели в пакете. Даже при
`mode=local` и `substitute=false` в тесте эти данные подтверждают только
работу маршрута. Реальные веса и данные в Cloud не использовались.

### Домашний запуск после принятия CD-007

Сначала отдельно пройдите [проверку одной пары из PR №22](https://github.com/InsightofSPb/Facade_Change_Benchmark/blob/1463ff0f73104cbe33962129b1720312af18583a/docs/2026-10-17_real_robustness.md#cd-006-home),
включая паритет и восстановление всех трёх комбинаций из файлов. Затем
замените пути и оба ID на разрешённые. Используйте фактическую дату
запуска и свободный каталог вне входов и предшествующих запусков.

Нужны завершённая подготовка, доступные исходный запуск и снимок,
один проверенный список с SHA-256 этого манифеста, локальные исходники
и checkpoint ViT-S/14. До вычислений проверяются **все** запрошенные
ID, принадлежность VAL / PREVIOUS, уникальность исходной единицы,
здание, вид, порядок дат, файлы и хеш RGB с поддержкой. Пустой список,
повторы, чужая пара, TEST, X1 и синтетическая калибровка недопустимы.

```bash
python -s -B -m scripts.real_eval.real_robustness score-pairs \
  --prepared /private/val/prepared --selection /private/val/reviewed_selection.json \
  --pair-ids VAL_PAIR_A VAL_PAIR_B --source-root /private/sources/dinov2 \
  --checkpoint-path /private/weights/dinov2_vits14_pretrain.pth \
  --layer-weights 0.125 0.125 0.25 0.5 --layer-head diagnostic \
  --out /private/runs/2026-12-18-cd-007-001
```

Ожидаются `completed`, код выхода 0 и две группы по девять карт. На исходной
сетке раннего кадра сохраняются RGB-DIFF, SSIM, блоки 2, 5, 8, 11, среднее,
сумма с заданными весами и фиксированная голова 4→2→1 с 13 параметрами.
Поздний RGB уже приведён к ранней опоре. Повторного выравнивания,
масштабирования, подбора параметров или порога нет.

### Чтение результатов и условия остановки

- Откройте `<out>/summary.json`. В `pairs[]` указаны ID, входы, хеши,
  стадия, статус, причина, ссылки на дочерние каталоги `children.pair.path`
  и `children.layers.path`, а в `maps` — пути и SHA-256 маркеров и NPZ.
  В каждом `children.layers.path/summary.json` проверьте `mode="local"`
  и строго булево `substitute=false`. Сверьте ID и входы обоих запусков.
- Два прохода на пару включают эталон. Для блока 11 и эталона конечные
  значения должны занимать всю непустую геометрическую поддержку G,
  вне G нужны NaN, максимальная абсолютная ошибка на G ≤ `1e-6`.
  При отказе смотрите `final_layer_parity` в индексе и `events.jsonl`
  слоёв. Пробел в любом блоке, даже на пикселе с меткой 255, исключает
  комбинации. G остаётся неизменной.
- Для каждой пары повторите файловую сверку из [CD-006](#cd-006-home)
  с каталогом слоёв из индекса. Используйте только блок Python, отчёт
  сохраняйте отдельно от пакета. Ошибка среднего и взвешенной суммы после
  приведения к float32 должна быть нулевой, головы ≤ `1e-6`. При ошибке
  идентификации, режима, покрытия, паритета или восстановления остановите
  расширение выборки.
- NPZ содержит `scores`, `support`, `method_support`, `labels` и
  `evaluable = support & (labels != 255)`. Смотрите покрытие, `valid_pixels`,
  `positive_pixels`, `stable_pixels` и AP с группировкой равных оценок.
  При отсутствии положительных пикселей AP равна `null` с причиной
  `no_changed_pixels`. Пустая область оценки даёт `unavailable`.
  Для стабильных пикселей (`labels == 0`) в `stable_scores` приведены
  медиана, p95 и p99 с линейной интерполяцией по позиции `(n − 1) × q`
  от нуля. При отсутствии таких пикселей сводка равна `null`.
  Действует `no_authorised_frozen_threshold`. Бинарных прогнозов, TP,
  FP, FN и FPR нет.
- В `matched.buildings` входят сводки по зданиям. Сравниваются одни и те
  же полные пары, для AP нужны положительные пиксели. Сначала усредняются
  пары здания, затем здания с равным весом. `delta_ap_vs_rgb_diff` —
  средняя парная разность AP относительно RGB-DIFF. Счётчики пар и зданий
  для AP и стабильных пикселей раздельные. Пропуски не заменяются нулями.
- `pairs[].extraction` хранит общее время извлечения и пиковую RSS процесса
  на тот момент (максимум с начала работы процесса). `work` учитывает
  новые извлечения и отдельно время базовых методов и трёх комбинаций
  в `separate_map_seconds`. Версии библиотек и набор инструкций CPU, который использует
  PyTorch, записаны в `run.json` в разделе `environment`.

### Продолжение в новом каталоге

Ошибка одной пары сохраняет успешные результаты остальных. Частичный
итог даёт `completed_with_failures` и ненулевой код выхода. Прерывание
клавиатурой записывается как `interrupted`. Нарушение целостности общих
входов останавливает весь запуск. Устраните причину отказа до продолжения.

```bash
python -s -B -m scripts.real_eval.real_robustness score-pairs \
  --prepared /private/val/prepared --selection /private/val/reviewed_selection.json \
  --pair-ids VAL_PAIR_A VAL_PAIR_B --source-root /private/sources/dinov2 \
  --checkpoint-path /private/weights/dinov2_vits14_pretrain.pth \
  --layer-weights 0.125 0.125 0.25 0.5 --layer-head diagnostic \
  --resume-from /private/runs/2026-12-18-cd-007-001 \
  --out /private/runs/2026-12-18-cd-007-002
```

Оставьте прежние каталоги на месте. При совпадении кода, среды, модели,
конфигурации, списка ID с порядком и отпечатков входов пакет повторно
проверяет контракты и хеши завершённых пар. В новом индексе на них
указывают `origin` и `reused=true`. Их время и проходы повторно
не учитываются. Незавершённые пары получают два новых каталога.
При расхождении данных для повторного использования команда останавливается.
Для изменённых входов нужен самостоятельный запуск без `--resume-from`.

<a id="cd-008"></a>
## CD-008 · Девять карт в десяти условиях

Флаг `compare-layers --all-conditions` требует `--include-mean`, веса
`0.125 0.125 0.25 0.5` и `--layer-head diagnostic`. Обычный
`compare-layers` сохраняет три синтетических условия или одну исходную
локальную пару. `score-pair`, пакетный `score-pairs` и продолжение CD-007
используют прежние команды.

### Воспроизведение на CPU

Выполните из корня проекта в подготовленной среде. Для каждой попытки
создавайте отдельный каталог с фактической датой. Команды ниже используют
только процедурные входы и подставную модель.

```bash
(
  set -eu
  dst=$(mktemp -d ../2026-12-21-cd008-XXXXXXXX)
  python -s -B -m scripts.real_eval.real_robustness controls --synthetic --out "$dst/controls"
  python -s -B -m scripts.real_eval.real_robustness compare-layers \
    --controls-run "$dst/controls" --all-conditions --include-mean \
    --layer-weights 0.125 0.125 0.25 0.5 --layer-head diagnostic --out "$dst/matrix"
  printf '%s\n' "$dst"
)
```

**Ожидаемый результат** — код 0 и `completed`. Один процедурный фасад
TRAIN даёт H0 с неизменной сценой и H1 с известным изменением, включая
деталь 2×2. На сетке 32×48 с seed 42 проверяются RGB-DIFF, SSIM, блоки
2, 5, 8, 11, арифметическое среднее, взвешенная сумма и фиксированная
голова 4→2→1 с 13 параметрами. Извлечение блоков и эталона выполняется
один раз на случай. Всего 21 извлечение с калибровкой, 42 прохода модели.

`robustness_prepare.control_arrays` берёт исходное позднее RGB для каждого
элемента `CONTROL_SPECS`. Сетка раннего кадра и целевые маски неподвижны.
Условия задают один остаточный сдвиг по +x на 0, 1, 2, 4 или 8 px,
экспозицию ×0,75, диагональную тень, окклюзию, размытие либо JPEG.
Единственный чистый вариант — `shift_0`. Сдвиг заполняет край нулями
и пересчитывает G. Повторное совмещение и изменение размера исключены.
Для повторения освещения в S2 используйте `config.condition_specs` из
`experiment_contract.json` и `cases[].nuisance_parameters`. Экспозиция
и тень работают в линейном RGB. Для тени используются `diagonal`,
сила 0,35 и ширина края 0,035. Остальные параметры приведены в
[описании контролей](#cd-001).

### Проверка таблицы

В `matrix/summary.json` поле `per_pair` и файл `matrix/per_pair.csv`
содержат одну и ту же таблицу. Ключ строки — `pair_id`, `condition`,
`variant`. Ожидаются 180 уникальных строк, включая 40 проверенных карт
из `controls` и 140 новых. `score_path` указывает на NPZ, `unit_path`
на маркер. Сверяйте `artifact_sha256` для файла, `scores_sha256` для
массива и `unit_sha256` для маркера. `artifact_path` задан относительно
`artifact_root`. Сохраните оба каталога. В `work` время извлечения
учтено один раз, отдельно от базовых методов и комбинаций.

`calibration` и `thresholds.json` описывают девять рабочих точек на
отдельной чистой основе VAL H0. Две точки взяты из проверенных контролей,
семь вычислены по одному разу отдельно для каждого выхода. Порог
применяется по строгому правилу `score > threshold` при бюджете FPR 5%
на калибровке. Результаты с помехами этот бюджет могут превышать.
Для связи смотрите `calibration_unit_id` и `calibration_run_id`.
Калибровочные единицы, D и X1 исключены из знаменателя.

Геометрия G, видимость V и известность разметки K хранятся раздельно.
Оценка использует G ∩ V ∩ K, что эквивалентно `labels != 255`.
Проверяйте `method_pixels`, `covered_valid_pixels` и `lost_*_pixels`.
Окклюзия исключает закрытую область из V. Контрольные значения H1
одинаковы у всех полных методов.

| Условие | G | G ∩ V | Оцениваемые | Стабильные | Положительные | Малые положительные |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `shift_0` | 1500 | 1500 | 1499 | 1392 | 107 | 4 |
| `shift_1` | 1468 | 1468 | 1467 | 1360 | 107 | 4 |
| `occlusion` | 1500 | 1338 | 1337 | 1234 | 103 | 0 |

FPR равна `fp / stable_pixels`, полнота малых деталей равна
`detected_small_pixels / small_pixels`. При полном закрытии детали
`hidden_small_pixels=4` и `recall_small=null`. Для H0 AP и малая полнота
не определены, FPR доступна. Причины пропусков приведены в полях
`*_reason`. AP учитывает совпадающие оценки. В `matched.by_condition`
сравниваются полные девятки на совпадающих входах в пределах одного
условия и гипотезы. Сначала усредняются пары здания, затем здания.
`building_count` показывает число участвующих зданий. Процедурный пример
проверяет исполнение, вывод о качестве модели на реальных фасадах отложен.

### Одна домашняя пара VAL / PREVIOUS

**Ожидает отдельного разрешения.** Сначала выполните
[проверку одной пары по PR №22](https://github.com/InsightofSPb/Facade_Change_Benchmark/blob/1463ff0f73104cbe33962129b1720312af18583a/docs/2026-10-17_real_robustness.md#cd-006-home).
Укажите фактический завершённый каталог `score-pair` для проверенного ID
с теми же кодом и средой. Подставьте одобренные локальные исходники,
веса и новый путь. В Cloud этот маршрут проверяется только на сгенерированной
паре с подменой загрузки модели (mocked).

```bash
python -s -B -m scripts.real_eval.real_robustness compare-layers \
  --pair-run /private/runs/VERIFIED_RGB_PAIR --pair-id APPROVED_VAL_PAIR_ID \
  --source-root /private/sources/dinov2 \
  --checkpoint-path /private/weights/dinov2_vits14_pretrain.pth \
  --all-conditions --include-mean --layer-weights 0.125 0.125 0.25 0.5 \
  --layer-head diagnostic --out /private/runs/2026-12-21-cd008-home-001
```

Ожидаются 90 строк одной наблюдаемой пары, 10 извлечений и 20 проходов.
Две чистые базовые карты переиспользуются, остальные 18 пересчитываются.
Сверьте все девять карт `shift_0` с одиночной цепочкой. При наличии
только общей опоры сдвиг использует консервативное пересечение
`G₀ ∩ shift(G₀)` с пометкой `joint_intersection_shifted_joint`.
Естественная видимость неизвестна. `visible_pixels` равен `null`,
внесённая окклюзия исключается из оценки. Не приписывайте переходу H0,
H1 или разметку малых дефектов. Доступны AP и `stable_scores` с медианой,
p95 и p99 по линейной интерполяции. Действует
`no_authorised_frozen_threshold`. Синтетические пороги не переносятся,
бинарных прогнозов, матрицы ошибок, FPR и пороговой полноты нет.

**Остановитесь** при несовпадении ID, кода, данных, опоры, весов или
неожиданном пороге. Проверьте `mode=local` и `substitute=false`, а также
фактическую загрузку локального ViT-S/14, `model.checkpoint_loading`
со значением `weights_only`, `model.sources` и SHA-256 одобренного checkpoint
в контракте. Одни флаги не подтверждают использование настоящей модели.
Для блока 11 и эталона маски конечных значений обязаны совпасть с полной
непустой G, за её границей нужны NaN. Допуск на G — `1e-6`. При отказе
смотрите `final_layer_parity` в `events.jsonl`. Пропуск опоры любого
входного блока исключает комбинации. Статусы `failed` и
`completed_with_failures` требуют проверки причины и нового каталога
для следующей попытки. В этом режиме CLI возвращает ненулевой код.

<a id="cd-010"></a>
## CD-010 · Пакетная проверка устойчивости и окна C2.5

`score-pairs --all-conditions` запускает для каждой проверенной пары VAL/PREVIOUS
цепочку CD-002 и CD-008 из одного набора входов. Без флага действует прежний
формат CD-007 с девятью картами на пару. Режим входит в контракт продолжения.

До расчёта первой пары проверяется вся выборка. Разным переходам нужны
отдельные исходные архивы RGB-DIFF и отдельные подготовленные файлы.
Для выбранных пар раннер сравнивает пути после раскрытия символьных
ссылок и проверяет, не указывают ли разные пути на один файл через
жёсткие ссылки. Отдельные файлы с одинаковым содержимым допустимы.
Размер `crop_xywh` должен соответствовать исходной сетке, а для тайла
`real-…-x…-y…` начало кропа должно совпадать с координатами в имени.

На исходной сетке раннего кадра применяем к позднему RGB каждое из десяти
условий `CONTROL_SPECS` независимо. Сдвиги +x на 0/1/2/4/8 пикселей используют
`G₀ ∩ shift(G₀)`. Остальные условия включают экспозицию ×0,75, диагональную
тень, окклюзию, размытие и JPEG. Повторного совмещения нет. GT остаётся на
месте. RGB-DIFF и SSIM для `shift_0` берём из CD-002. Одно извлечение на условие
даёт блоки 2/5/8/11, их среднее, фиксированную взвешенную сумму и голову 4→2→1.
Проверка блока 11 требует той же непустой G у обоих результатов, NaN вне G
и максимальную абсолютную ошибку на G не выше `1e-6`.

### Проверка на CPU

В корне проекта на двух процедурных парах с seed 42 и подменённым загрузчиком
проверяются 180 карт против двух одиночных цепочек, 18 карт без флага, окна,
сбой второй пары и продолжение. Числа этой проверки характеризуют только код.

```bash
env CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 PYTHONPATH="$PWD:$PWD/tests" \
  python -s -B -m unittest -v \
  tests.test_real_robustness_run.BatchPairTests.test_all_conditions_batch_parity_and_resume \
  tests.test_real_robustness_run.BatchPairTests.test_two_mocked_chains_match_all_nine_maps \
  tests.test_real_robustness_run.LayerRunTests.test_all_conditions_mocked_local_no_cutoffs \
  tests.test_real_robustness_run.BatchPairTests.test_parity_error_on_second_pair_then_resume_only_that_pair
```

### Две домашние пары после отдельного разрешения

В Cloud реальные данные и веса не запускали. Сохраните начатые на `932f8a6`
сравнения на своей ревизии. Для нового запуска используйте проверенную ревизию
CD-010, завершённую подготовку с доступными source run и snapshot, одобренные
исходники и checkpoint ViT-S/14. Замените пути и оба ID. Соблюдайте порядок
в `reviewed_selection.json`. Каталог `/private/runs` должен существовать и быть
закрытым. В Bash из корня проекта выполните

```bash
(
  set -eu
  src=/private/val
  dst=$(mktemp -d "/private/runs/$(date +%F)-cd-010-XXXXXXXX")
  printf '%s\n' "$dst"
  python -s -B -m scripts.real_eval.real_robustness score-pairs \
    --prepared "$src/prepared" --selection "$src/reviewed_selection.json" \
    --pair-ids VAL_PAIR_A VAL_PAIR_B --source-root /private/sources/dinov2 \
    --checkpoint-path /private/weights/dinov2_vits14_pretrain.pth \
    --layer-weights 0.125 0.125 0.25 0.5 --layer-head diagnostic \
    --all-conditions --out "$dst/batch"
)
```

Проверьте `run.json`, `request.json`, `experiment_contract.json`, `events.jsonl`
и `summary.json`. Для двух полных пар ожидаются `completed`, `mode=local`,
`substitute=false`, 180 строк, 20 извлечений и 40 проходов. Сверьте фактический
загрузчик, SHA-256 исходников, весов, входов и дочерних запусков. При расхождении
или появлении порогов остановите интерпретацию. Синтетическая калибровка,
бинарные прогнозы, TEST и X1 исключены.

- `pairs` содержит все запрошенные переходы, `children`, хеши, причины, паритет,
  `origin` и `reused`. Строки `per_pair` и `per_pair.csv` имеют ключ
  `(pair_id, condition, variant)`. Вложенные значения CSV записаны в JSON.
- В `matched.by_condition` сопоставьте `requested` с `pair_count` и `pair_ids`
  полных девяток. Сначала усредняйте пары внутри здания, а затем здания
  с равными весами. Число зданий с определённой метрикой указано отдельно.
- Естественная видимость неизвестна. Из G исключайте внесённую окклюзию,
  для оценки по меткам дополнительно исключайте неизвестные пиксели.
  Поля `geometric_loss_vs_shift_0` и `valid_loss_vs_shift_0` показывают
  потери геометрической и оцениваемой областей относительно чистого входа. Пробелы метода
  учитываются отдельно в `lost_geometric_pixels` и `lost_valid_pixels`.
- `mean_abs_delta_vs_shift_0` измеряет чувствительность карты на общей G без
  внесённой окклюзии независимо от GT. Разности AP и медианы на стабильных
  пикселях считаются на общей оцениваемой части. В каждом элементе
  `matched.by_condition` поле `paired_ids` перечисляет пары для каждой из
  трёх метрик изменения. Нужны полные девятки и в `shift_0`, и в текущем
  условии, а также определённое значение метрики у всех девяти вариантов.
  Отсутствие положительных пикселей исключает пару из расчёта разности AP.
  При отсутствии стабильных пикселей не определена разность медиан.
  Состав `pair_ids` текущего условия и потери площади считаются отдельно.
  Без истинных событий нельзя делать вывод о точности обнаружения.
- `work` учитывает только новые извлечения и проходы, включая неудачные попытки
  с записанным паритетом. `cost` содержит секунды и пиковую RSS процесса в байтах.

При локальной ошибке второй пары CLI возвращает 1, `completed_with_failures`
сохраняет первую пару и её 90 строк. Для продолжения повторите команду с теми же
входами, добавив `--resume-from /путь/к/предыдущему/batch` и новым `--out`.
Оставьте предыдущие каталоги на месте. До зачёта первой пары и повторного
расчёта проверяются все сохранённые успешные пары. Хеши окон и всех
артефактов из дочерних индексов сверяются с индексом `run.json` пакета,
который создал пару (`origin`). Проверка охватывает карты, маркеры `units`
и документы, включая отдельный `per_pair.csv` запуска `layers`.
Заимствованные файлы остаются в исходном каталоге. У прерванного пакета
в индексе могут быть только четыре верхнеуровневых документа. Сами окна
и дочерние результаты всё равно проверяются, как и все имеющиеся записи
для них. Исправная первая пара не требует новых вызовов, второй нужны
20 проходов. Причину исключения смотрите в `pairs[].reason` и журналах детей.

Перед завершением пакет сверяет `per_pair.csv` и `summary.json` с результатами
расчёта и повторно проверяет ссылки и общие входы. Расхождение при публикации
даёт `failed` и ненулевой код выхода. Путь указан в `run.json`. Уже записанная
сводка остаётся для диагностики как `YYYY-MM-DD-failed-summary.json`.
Такой запуск нельзя использовать для продолжения. При изменении контракта
начните независимый запуск.

### Чтение окна без модели

`pairs[].c25` указывает на файл `windows/YYYY-MM-DD-<pair_id>.json` в исходном
запуске. Ранний RGB берётся из RGB-DIFF чистой пары, поздний — из RGB-DIFF
условия. Все девять методов используют одну сетку и те же байты uint8.
Общие маски находятся в NPZ блока 2, `method_support` — в NPZ каждого метода.
Хеш массива относится к байтам в порядке C. `units` связывает варианты
с `unit_id`. Восстанавливайте RGB по ссылкам из описания окон.

`grid_id` — SHA-256 компактного JSON от `[pair_id, condition, crop_xywh,
[height, width], window_grid]` с сортировкой ключей и кодировкой UTF-8.
Окна 32×32 с шагом 16 заканчиваются на первом покрытии края. `xywh`
содержит границы до дополнения нулями справа и снизу. Доля `valid_fraction`
равна числу пикселей G вне внесённой окклюзии, делённому на 1024. Цвет 0
допустим. На сетке 48×64 получится шесть окон без дополнения. Для проверки
первого окна укажите полный путь к каталогу завершённого пакета.

```bash
read -r -p 'Каталог batch: ' batch
python -s -B - "${batch:?}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def verified(link):
    path = Path(link["path"])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == link["sha256"], path
    return path


root = Path(sys.argv[1])
run = json.loads((root / "run.json").read_bytes())
assert run["status"] == "completed" and run["config"]["all_conditions"]
summary = verified(dict(path=root / "summary.json", sha256=run["artifact_sha256"]["summary.json"]))
index = json.loads(summary.read_bytes())
pair = index["pairs"][0]
plan = json.loads(verified(pair["c25"]).read_bytes())
case = plan["conditions"]["shift_0"]
key = json.dumps([case["grid_id"], 0, 0], separators=(",", ":"))
uid = hashlib.sha256(key.encode()).hexdigest()[:32]
window, = (w for w in case["windows"] if w["window_id"] == uid)
x, y, width, height = window["xywh"]
region = np.s_[y:y + height, x:x + width]
pad = ((0, window["pad_bottom"]), (0, window["pad_right"]))
with np.load(verified(case["masks"]), allow_pickle=False) as data:
    valid = np.pad((data["support"] & ~data["synthetic_occlusion"])[region], pad)
assert valid.shape == (32, 32) and valid.mean() == window["valid_fraction"]
tiles = []
for link in (plan["reference"], case["source"]):
    with np.load(verified(link), allow_pickle=False) as data:
        rgb = data[link["key"]]
    assert rgb.dtype == np.uint8 and hashlib.sha256(rgb.tobytes()).hexdigest() == link["array_sha256"]
    tiles.append(np.pad(rgb[region], pad + ((0, 0),)))
delta = np.abs(tiles[1].astype(np.int16) - tiles[0])
print(uid, valid.sum(), delta[valid].max() if valid.any() else None)
print(index["work"], index["cost"])
PY
```

При переходе 0 → 255 модуль знаковой разности равен 255. Сравнение кодеков
и отдельные блоки MSDZip в этот запуск не входят.

<a id="cd-011"></a>
## CD-011 · C2.5 и C2.5a на сохранённых окнах CD-010

Из корня checkout в CPU-среде проекта после разрешения реального прогона
укажите именно `run.json` завершённого `score-pairs --all-conditions`
для проверенных VAL/PREVIOUS. Сохраните пути ко всей цепочке продолжений,
исходным дочерним каталогам, картам, маркерам и окнам. Родитель может
иметь другой хеш кода. Веса и повторные вызовы модели не нужны.

```bash
python -s -B -m scripts.real_eval.real_robustness score-compression \
  --batch-run /private/cd010/run.json \
  --out "/private/runs/$(date +%F-%H%M%S)-cd011"
```

Можно добавить `--msdzip-run /private/robustness/run.json` от прежней
команды `run` с `msdzip_abs`. Учитываются только сохранённые H1 с совпадающими
манифестом, выбором, наблюдениями, исходным архивом и точным хешем RGB и
геометрии. Проверяются контракт, запись старта или продолжения, модель и
checkpoint по метаданным, маркер и файл карты. В `contract.tasks` должна
ровно один раз встречаться пара `["H1", "original"]` для `shift_0` или
`["H1", "<условие>"]` с точным именем для остальных условий. H0 и H1
проверяются раздельно. Допускается частичное покрытие. При отсутствии
декларации, ошибке формата или дубликате причина исключения сохраняется
в результатах, остальные методы остаются доступны. У старого протокола
есть только original, exposure и shadow для H1. Совпадение названия без
совпадения байтов недостаточно. Неподходящие карты получают причину
исключения. `msdzip_nll` хранит среднее по каналам −log₂ p в битах на
входной байт. Это оценка вероятности. Размеры реальных потоков измеряются
отдельно.

План окон и каждый NPZ с RGB, масками, B11 или принятой картой MSDZip
читаются из того же буфера, для которого проверен SHA-256. Несовпадение
при чтении этих входов останавливает запуск со статусом `failed`.
Путь к файлу записывается в `run.json`. Перед публикацией хеши входов
проверяются повторно.

### Измерения

На исходной сетке берём ранний кадр из чистого RGB-DIFF, поздний из
RGB-DIFF текущего условия, общие маски из B2 и карту с опорой из B11.
Модуль разности вычисляем через int16. За пределами геометрии и в области
искусственной окклюзии байты нулевые. Маска видимости независима от GT.
Сетка CD-010 с шагом 16 останавливается при первом покрытии края, справа
и снизу дополняется нулями до 32×32. По видимым пикселям считаем среднее
абсолютное изменение RGB и среднее трёх эмпирических энтропий в битах.
Пустые окна сохраняют координаты и причину исключения.

Каждый вызов создаёт независимо декодируемый кадр. Проверено с Python
3.12.14, `zstandard` 0.25.0 (Zstd 1.5.7) и `openzl` 0.3.0. Последние
два пакета опциональны. Версии и настройки текущего запуска находятся в
`experiment_contract.json → codecs`. Статически встроенная в Python
liblzma может не выдавать номер версии, тогда поле `liblzma` равно `null`.

- XZ использует Python lzma, LZMA2, preset 3, CRC64 и чередование RGB.
- Zstd использует уровень 3, размер содержимого в кадре, без словаря и
  контрольной суммы. Сравниваем RGBRGB… и последовательные плоскости R,G,B.
- OpenZL использует формат 27, обе контрольные суммы и строгий FunctionGraph.
  В joint один вход Serial на 3072 байта, в separate три входа по 1024 байта
  в одном кадре. У каждого входа своё назначение Zstd уровня 3. Проверяем
  фактические размеры на входах графа и число декодированных выходов.
  Встроенное сохранение блока при расширении включено. Считаем все байты
  полученного кадра, включая служебные, даже при расширении.

Точное совпадение всех декодированных байтов обязательно. Для L байтов
записываем 8L/1024 на RGB-пиксель и 8L/3072 на байт входа. Нативная карта
усредняет вторую величину по покрывающим видимый пиксель окнам, вне опоры
остаётся NaN. Для C2.5a нужны все 1024 видимых пикселя. Один порядок целых
троек для всех кодеков задаёт PCG64 с целочисленным seed из SHA-256 строки
`42:<window_id>` в ASCII (big-endian). Переставляем тройки до раскладки.
Сравниваем байты после перестановки минус исходные и 8ΔL/1024. Сравнивать
сумму `permuted_bytes` следует с `eligible_original_bytes`. Для сравнения
по зданиям `mean_delta_bytes` сначала усредняет парные разности окон внутри
пары и условия. Эта разность
показывает чувствительность к порядку. Вывод о качестве обнаружения
требует отдельной проверки на зданиях.

### Сравнение и чтение

Выше означает больше свидетельств изменения. B11 сохраняет исходную шкалу.
Для сравнения делим амплитуду на 255, энтропию на 8, к длинам и NLL в битах
на байт применяем 1−exp(−x/8) после усреднения перекрытий. Первичные варианты
фиксированы заранее — Zstd interleaved и OpenZL separate. Объединения B11
с одним из Zstd, OpenZL, MSDZip и с двумя MSDZip и OpenZL используют
равные веса. Общая опора группы — пересечение видимости и конечных оценок.
Известная метка нужна только для метрик с GT. AP учитывает совпадающие
оценки совместно, без положительных пикселей равна `null`. Медиана без
стабильных пикселей также равна `null`. Изменение карты относительно
`shift_0` считается на общей опоре обеих карт. Сначала считаем показатели
пары, затем среднее по парам здания и среднее с равным весом зданий.
Состав и идентификаторы сохраняются отдельно для каждого условия и набора
доступных методов. Порог и бинарные решения отсутствуют.

В `run.json` проверяйте статус и `artifact_sha256`. В `request.json` и
`experiment_contract.json` записаны входы, хеши производителя и потребителя,
правила сравнения и версии. В `YYYY-MM-DD-windows.jsonl` одна строка
на окно со всеми измерениями. В `maps/YYYY-MM-DD-<grid_id>.npz` находятся
сырые карты контролей, B11, доступные объединения, маски и `counts`.
В `per_pair.csv` и `summary.json → per_pair` одна строка на пару и условие.
`by_condition` хранит состав групп и средние. Время в секундах относится
к вызовам кодирования и декодирования, пиковый RSS в байтах — ко всему
процессу. Проверка без моделей по уже сохранённому результату восстанавливает
карту XZ и счётчик каждого пикселя.

```bash
OUT=/private/runs/2026-12-23-120000-cd011  # укажите созданный каталог
python -s -B - "$OUT" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
def read(name):
    return json.loads((root / name).read_text(encoding="utf-8"))

run = read("run.json")
assert run["kind"] == "real_robustness_compression"
assert run["status"] == "completed" and run["run_id"] == root.name
for folder, index in ((root, run["artifact_sha256"]),
                      (None, read("experiment_contract.json")["inputs"])):
    for name, expected in index.items():
        path = folder / name if folder else Path(name)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, path
summary = read("summary.json")
assert summary["status"] == "completed"
table = root / summary["windows"]["path"]
groups = {}
with table.open(encoding="utf-8") as stream:
    for row in map(json.loads, stream):
        groups.setdefault(row["grid_id"], []).append(row)
assert sum(map(len, groups.values())) == summary["windows"]["count"]
for case in summary["per_pair"]:
    with np.load(root / case["artifact_path"], allow_pickle=False) as data:
        visible = data["visible"]
        count = np.zeros(visible.shape, np.uint16)
        total = np.zeros(visible.shape)
        for window in groups.pop(case["grid_id"]):
            x, y, w, h = window["xywh"]
            area = np.s_[y:y+h, x:x+w]
            support = visible[area]
            assert support.sum() == window["visible_pixels"]
            if support.any():
                size = window["measurements"]["xz"]["original"]["bytes"]
                count[area] += support
                total[area] += support * (8 * size / 3072)
        np.testing.assert_array_equal(count, data["counts"])
        np.testing.assert_array_equal(count > 0, visible)
        np.testing.assert_allclose(data["xz"][visible],
                                   total[visible] / count[visible])
        assert np.isnan(data["xz"][~visible]).all()
assert not groups
print(summary["comparisons"], summary["windows"]["count"], summary["cost"])
PY
```

При любом несовпадении или статусе запуска, отличном от `completed`,
остановите интерпретацию и проверьте `run.json` и `events.jsonl`.
`completed` означает корректное исполнение. Проверьте отдельно
`summary.json → comparisons`. Недоступный кодек оставляет пригодные
измерения других методов, но сравнение неполно. Если `five_variants`
имеет значение `unavailable`, используйте только указанные подгруппы, не переносите
выводы на полный набор. После исправления зависимости или выбора целого
источника повторите запуск с новым `--out`. Предыдущие каталоги не меняйте.

<a id="cd-002"></a>
## CD-002 · Одна проверенная пара на CPU

Команды выполняйте из корня ветки `dev_late_cd_002` в среде проекта.
В базе `dev_late` на `0cef0a384635c7382395cc924c2db39db0dca5f7` уже есть
блок D и CD-001. Команда `score-pair` добавлена в CD-002. Патчи не нужны.
Для каждой попытки нужен новый `--out` отдельно от входов. При повторе
обновите номер запуска и ссылки на него во всех следующих командах.
Остановитесь при ошибке команды или статусе, отличном от `completed`.

### Воспроизведение на фикстурах

**Проверено в Cloud на CPU.** Первая команда создаёт матрицу, пороги и две
версии синтетической TRAIN-пары. Вторая только проверяет паспорт X1.
Две последние независимо сохраняют карты для X1 и локального входа.

```bash
python -s -B -m scripts.real_eval.real_robustness controls --synthetic --out runs/2026-12-16-cd-002-fixture-001

python -s -B -m scripts.real_eval.real_robustness controls --preflight \
  --passport runs/2026-12-16-cd-002-fixture-001/fixture/x1-passport.json \
  --out runs/2026-12-16-cd-002-preflight-001

python -s -B -m scripts.real_eval.real_robustness score-pair \
  --passport runs/2026-12-16-cd-002-fixture-001/fixture/x1-passport.json \
  --pair-id pair-A --fixture-run runs/2026-12-16-cd-002-fixture-001 \
  --out runs/2026-12-16-cd-002-x1-001

python -s -B -m scripts.real_eval.real_robustness score-pair \
  --prepared runs/2026-12-16-cd-002-fixture-001/fixture/local \
  --selection runs/2026-12-16-cd-002-fixture-001/fixture/local/reviewed_selection.json \
  --pair-id local-A --fixture-run runs/2026-12-16-cd-002-fixture-001 \
  --out runs/2026-12-16-cd-002-local-001
```

**Проверено на фикстурах.** Ниже приведены выбранные тесты и проверка изменений
относительно базы.

```bash
python -s -B -m unittest -v \
  tests.test_real_robustness_prepare.ReviewedPairTests \
  tests.test_real_robustness_prepare.X1PairTests \
  tests.test_real_robustness_run.PairRunTests \
  tests.test_real_robustness_run.ControlRunTests \
  tests.test_real_robustness_report.PairMetricTests \
  tests.test_real_robustness_report.ControlMetricTests
git diff --check 0cef0a384635c7382395cc924c2db39db0dca5f7 HEAD
```

`--fixture-run` разрешён только для процедурных входов. Проверяются исходные
RGB, геометрия, маска, привязка паспорта или манифеста к запуску,
код методов, `thresholds.json`, записи и карты чистого синтетического VAL H0.
Пороги каждого метода вычисляет `controls --synthetic` на отдельной основе
при бюджете FPR 5%. `score-pair` применяет сохранённый строгий `>` без подбора.
Автоматический `reviewed_selection.json` принадлежит только искусственному примеру.

### Что проверять в результатах

- `controls --preflight` пишет `summary.json → x1` без карт и решений.
  `input_status=verified` подтверждает чтение, `real_run_ready=false` сохраняется.
- В каждом `score-pair` откройте `summary.json → pair` и две строки `per_pair`.
  `scope=project_pair_diagnostics`, `official_score=null`. Маршруты не усредняются.
  `run.json` содержит ID, статус, версии, хеши кода, конфигурации и результатов.
  В `experiment_contract.json` проверьте `inputs` и `operating_points`.
  По `unit_id` найдите `units/<unit_id>.json`, затем `artifact_path` и SHA-256
  соответствующего `maps/<unit_id>.npz`.
- В NPZ сохранены исходные `reference`, `source` и геометрическая `support`.
  Только эти три массива получает метод. `scores` — float32 на ранней решётке
  `[y,x]`, NaN вне опоры. `method_support` показывает конечные оценки.
  `evaluable` задаёт фиксированное пересечение `support` с известными `labels`.
  Видимость не размечена (`visibility=unknown`). Перекрытие её не доказывает.
  Внутренний код 255 исключён. Локально сохраняются битовые маски классов,
  для X1 — исходная маска `raw_labels` и перевод `target`.
- `valid_pixels` и `available_fraction` показывают площадь оценки и её долю от H×W.
  `lost_geometric_pixels` и `lost_valid_pixels` показывают пропуски метода на опоре
  и на оцениваемой области. Если потеряна часть опоры или нет оцениваемых
  пикселей, строка получает `unavailable` с причиной, запуск —
  `completed_with_failures`. Не сокращайте знаменатель. Если все оцениваемые
  пиксели стабильны, `average_precision` равна `null` с причиной `no_changed_pixels`.
  Без разрешённого порога карта и AP остаются, `prediction` и TP/FP/FN/TN отсутствуют.

### Измерено на синтетике 2026-12-16

На `local-A` и `pair-A` совпали карты каждого метода и все четыре счётчика.
На сетке 16×24 из 384 пикселей оценены 383. Изменение занимает `[3:5,14:16]`.
В `[1,2]` у локальной пары неизвестен набор классов, у X1 исходный код 7.
Внешний код 255 означает изменение **только в этой фикстуре**. При обоих
порогах `> 0` получены следующие значения.

| Метод | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: |
| RGB-DIFF | 4 | 0 | 0 | 379 |
| SSIM | 4 | 116 | 0 | 263 |

Для матрицы 32×48 взяты строки из `runs/2026-12-16-cd-002-fixture-001/per_pair.csv`.
В столбцах FP после дробной черты указано число оцениваемых стабильных пикселей.
Малое изменение H1 занимает `[10:12,34:36]`.
У H0 нет положительных пикселей, поэтому `recall_small` не определена.

| Метод | Поздний кадр | FP H0 | FP H1 | Найдено малых пикселей H1 |
| --- | --- | ---: | ---: | ---: |
| RGB-DIFF | чистый | 0/1499 | 0/1392 | 4/4 |
| RGB-DIFF | сдвиг +1 px по x | 1461/1467 | 1354/1360 | 4/4 |
| RGB-DIFF | тень | 802/1499 | 729/1392 | 4/4 |
| SSIM | чистый | 0/1499 | 415/1392 | 4/4 |
| SSIM | сдвиг +1 px по x | 1467/1467 | 1360/1360 | 4/4 |
| SSIM | тень | 1038/1499 | 985/1392 | 4/4 |

После сдвига SSIM отметил все оцениваемые пиксели. Полнота 1 в этом случае
совместима с FPR 1. Бюджет 5% относится только к чистому VAL H0.
Одна пара проверяет ориентацию и воспроизводимость. Качество переноса неизвестно.

### Дома · команды ещё не проверены на реальных данных

**Сначала X1, только preflight.** Для уже разрешённой владельцем TRAIN-пары
нужны [паспорт](#cd-001), два исходных PNG, PNG маски и указанный в паспорте
официальный список, если он доступен. Путь ниже — пример локального размещения.

```bash
python -s -B -m scripts.real_eval.real_robustness controls --preflight \
  --passport /home/sasha/Facade_Change_Benchmark/data/x1/train/x1-passport.json \
  --out runs/2026-12-16-cd-002-home-x1-check-001
```

Сверьте `pair_id`, порядок ID и даты. Проверьте `unknown_fields` и `blockers`.
**Реальный X1 здесь останавливается.** Команда `score-pair --passport` без
фикстуры завершится отказом `official_protocol_unverified` и
`split_membership_unverified` до вызова методов. Для подсчёта по X1 сейчас
доступна только команда выше с явным `--pair-id pair-A` на синтетическом TRAIN.
Название набора, `license_confirmed` и хеш файла списка не дают разрешения.

Форма команды для реальной TRAIN-пары приведена для сверки интерфейса.
**Заблокировано, дома не запускать** до проверки релиза и реализации
проверки членства в разбиении.

```bash
python -s -B -m scripts.real_eval.real_robustness score-pair \
  --passport /home/sasha/Facade_Change_Benchmark/data/x1/train/x1-passport.json \
  --pair-id "${X1_TRAIN_PAIR_ID:?Нужен подтверждённый ID из TRAIN}" \
  --out runs/2026-12-16-cd-002-home-x1-001
```

**Локальная пара VAL / PREVIOUS.** Нужны уже подготовленные `manifest.json`,
NPZ и выгруженный после проверки галереи `reviewed_selection.json` из раздела 2.
Выберите один точный ID из `pair_ids`. Сверьте здание, вид, обе даты, геометрию,
исходную разметку и допуск границ. Введите ID по запросу Bash.

```bash
read -r -p 'Проверенный pair_id VAL из reviewed_selection.json: ' VAL_PAIR_ID
python -s -B -m scripts.real_eval.real_robustness score-pair \
  --prepared /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-prepared-001 \
  --selection /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-real-robustness-prepared-001/reviewed_selection.json \
  --pair-id "${VAL_PAIR_ID:?Нужен проверенный ID пары}" \
  --out runs/2026-12-16-cd-002-home-local-001
```

Ожидаются две карты и беспороговая диагностика с
`threshold_reason=no_authorised_frozen_threshold`. Исторический `report` с
его порогами здесь не вызывается. Смена набора размеченных классов между
наблюдениями требует проверки человеком. При отсутствии точного SHA-256
манифеста в выборе, неоднозначной записи `source_unit_id`, несовпадении
здания, `sequence_id`, `frame`, режима, VAL или хеша NPZ остановитесь.
Используйте согласованные исходники и новый каталог. Финальный TEST закрыт.

### X1 · что установлено и что передать чату CD

**Первый кандидат VL-CMU-CD.** [Alcantarilla et al., RSS 2016, §§ IV и VI.B,
рис. 8–9, табл. III](https://www.roboticsproceedings.org/rss12/p44.pdf)
описывают 1362 зарегистрированные пары, разметку структурных изменений и
маску неба. Авторы разделили последовательности на TRAIN (98, 933 пары)
и TEST (54, 429 пар). Подмножество TRAIN использовалось для валидации.
Показаны reference и зарегистрированный query, кривые ROC/PR и precision,
recall, F1 при FPR 0,10 и 0,01. Разрешение камер 1024×768 само по себе
не задаёт решётку маски в релизе. В Cloud прокси отклонил запрос к странице
`www.saistent.com/proj/RSS2016.html` с кодом 403, ссылка
`ghsi.github.io/proj/RSS2016.html` из [журнальной работы](https://doi.org/10.1007/s10514-018-9734-5)
вернула 404. Версия архива и условия использования не подтверждены.
[RSCD](https://arxiv.org/abs/2409.16850) описывает собственную VAL после
аугментации и усреднение F1 по парам. [Указанный в коде RSCD](https://github.com/ChadLin9596/Robust-Scene-Change-Detection)
вариант `binary255` нельзя автоматически приравнять к авторскому релизу.

**Резерв PSCD.** [Описание AIST](https://sakuradaken.net/pscd/) указывает
770 панорамных пар `t0/t1`, обрезку исходных панорам 4000×2000, раздельные
`mask_t0`, `mask_t1`, пересечение масок `mask` с пометкой *Not aligned*,
маски приватности и сенсора. Для CD приведены F1 и mIoU.
[Статья](https://arxiv.org/abs/1811.11985) описывает пять фолдов для
CSSCDNet на PSCD. Состав конкретного фолда не подтверждён.
[Условия AIST](https://sakuradaken.net/pscd/term_of_use.html) требуют согласия
до использования, только академических исследований, цитирования работы
в публикациях, разрешения на распространение, перехода на последнюю версию
с удалением старой. Основной, перспективный и отредактированный для статьи
варианты различаются. Точная версия не установлена.

До открытия любого реального маршрута X1 владельцу и чату CD нужно
подтвердить по материалам **одного** релиза следующие поля.

1. Авторский источник, имя и версия архива, контрольная сумма, права доступа,
   разрешённое использование и подтверждение условий владельцем.
2. Версия разбиения, единица группировки, ID последовательности или панорамы,
   точная строка официального TRAIN или VAL для группы и пары, соответствие
   обоих кадров и маски этой строке, наследование split производными.
   Кроме SHA-256 проверьте содержимое списка. Не назначайте VAL вручную.
3. Определение изменения, тип и все фактические коды stable/change/ignore,
   в том числе неопределённые области. Не переносите коды фикстуры.
4. Какой кадр раньше, какой уже перенесён, на чьей решётке задана маска,
   H×W, оси, область регистрации и правила исключения полей, неба,
   приватности, сенсора и окклюзий. Если нужна другая геометрия, преобразование
   кодов без документации или неизвестная область валидности, вход не поддержан.
5. Официальный evaluator, правила выбора рабочей точки, пустых масок,
   исключений и агрегации по парам или последовательностям. Файлы наборов
   не скачивались. Автоматической проверки членства и официальной оценки нет.

<a id="cd-001"></a>
## CD-001 · Синтетика и проверка паспорта X1

Действующие команды для объединённой базы приведены в [CD-002](#cd-002).
Режимы `controls` взаимоисключающие. При ошибке пути, формы, порядка, кодов
или SHA-256 проверьте `run.json` и восстановите согласованный вход. Не
подгоняйте хеши под изменённые байты.

### Паспорт одной пары

Первый кандидат VL-CMU-CD, резерв PSCD. Файлы ниже искусственные. Полностью
заполненный пример с хешами именно ваших PNG лежит в `fixture/x1-passport.json`.
В сокращённом примере `<sha256>` означает 64 строчные шестнадцатеричные цифры.

```json
{
  "dataset": "synthetic-x1", "version": "1",
  "split": "train", "split_version": "fixture-v1",
  "group_unit": "scene", "group_id": "scene-A", "pair_id": "pair-A",
  "orientation": "earlier_to_later", "axes": "yx", "shape_hw": [16, 24],
  "geometry": "aligned_identity", "valid_area": "full_grid",
  "observations": [
    {"observation_id": "a", "path": "a.png", "sha256": "<sha256>",
     "view_id": null, "observed_at": null, "available_at": null, "date_source": null},
    {"observation_id": "b", "path": "b.png", "sha256": "<sha256>",
     "view_id": null, "observed_at": null, "available_at": null, "date_source": null}
  ],
  "labels": {"path": "labels.png", "sha256": "<sha256>", "grid": "reference",
             "pair_id": "pair-A", "observation_ids": ["a", "b"]},
  "mask_codes": {"stable": [0], "change": [255], "ignore": [7]},
  "protocol": {
    "protocol_version": null, "primary_source": null, "access_terms": null,
    "license_confirmed": null, "official_split": null, "change_definition": null,
    "official_metric": null, "weight_exposure": null
  }
}
```

- Укажите исходные ID, версию данных и разбиения, реальное назначение `train`
  или `val` и единицу `scene`, `place` либо `route`. Все производные, кропы и
  одобренные алиасы наследуют одну группу. Проверка одной записи не устанавливает
  отсутствие утечки во всём корпусе. TEST запрещён ещё до открытия PNG.
- `official_split` при наличии задаётся объектом
  `{"split":"train","path":"train.txt","sha256":"<sha256>"}` для того же
  разбиения. Проверяются байты локального списка. Принадлежность пары списку
  и толкование первичного источника требуют отдельной проверки владельцем.
- Два PNG RGB/RGBA 8 бит и одна маска PNG L 8 бит уже совмещены на общей
  решётке раннего кадра. Пути относительны каталогу паспорта. Нет EXIF-поворота,
  ресайза или нового совмещения. Учитывается полная непрозрачность обеих дат.
  `observed_at` и `available_at` — дата съёмки и дата доступности в YYYY-MM-DD.
  При отсутствии даты оставьте `null`, порядок и его источник сохраните явно.
- Все исходные значения маски перечисляются без повторов. Внутренние коды
  `uint8` равны 0 для стабильности, 1 для изменения, 255 для ignore. В примере
  внешний 255 переводится в 1, внешний 7 в 255. При отсутствии ignore задайте
  пустой список. Неизвестный байт или неоднозначный код останавливает проверку.
- `weight_exposure` разделяет перенос без знакомства с целевым набором
  (`no_target_exposure`), знакомство или адаптацию (`target_exposed_or_adapted`)
  и неизвестное происхождение (`unknown` или `null`). Не объединяйте эти режимы.
  `rscd_*` обозначают варианты моделей. Для X1 здесь используются только
  RGB-DIFF и SSIM без весов, исключительно на искусственных PNG.

`--preflight` сохраняет результат чтения и происхождение в `summary.json → x1`
и `experiment_contract.json`. Карты, пороги и прогнозы не вычисляются.
`known_on_grid` учитывает геометрию и доступность меток, видимость при
окклюзиях неизвестна. Проверьте `unknown_fields` и `blockers`, включая первичный
источник, официальное разбиение и подтверждение лицензии. Даже успешное чтение
оставляет `real_run_ready=false`. Официальная метрика X1 и перенос на реальный
корпус не проверены. Городская пара относится только к локализации изменений.
Тип повреждения и пользу истории по ней установить нельзя.

### Матрица и контроль D

- Все варианты одной основы TRAIN используют одну группу и неизменный эталон
  32×48, seed 42. H0 сохраняет деталь, H1 добавляет процедурный `paint_patch`
  и белый квадрат `[10:12,34:36]`. Для каждого уровня берётся исходный поздний
  RGB. Остаточный сдвиг вдоль +x равен 0, 1, 2, 4 или 8 px. Край заполняется
  нулями вне опоры. Остальные уровни по одному — экспозиция ×0,75, диагональная
  тень 0,35 с краем 0,035, окклюзия `[.68,.25,.88,.8]` цвета `[62,68,58]`,
  размытие σ=0,8 px, JPEG quality 70. Реальное повторное совмещение, поворот
  и перспектива отложены.
- Чистый H0 другой основы VAL задаёт по одному порогу на метод. Используется
  `calibrate_thresholds` с FPR ≤ 5% и строгим `>`. На тождественных RGB
  оба порога равны 0. Это проверка фиксации порога, гарантий FPR при помехах
  нет. Не подставляйте пороги TRAIN из crop benchmark или LOFO. При будущем
  переносе калибровка проводится вне целевого TEST. У нативной бинарной маски
  сохраняется авторская рабочая точка.
- Единица оценки — целый переход на одной сетке. Перекрывающихся тайлов здесь
  нет. Для подачи на вход сначала нужна собранная карта. В `maps/*.npz`
  `support` = G с учётом alpha и сдвига, `true_visibility` = V, `known` = K,
  `method_support` — конечные оценки метода. Методы получают только два RGB и G.
  `target` в координатах эталона неизменен. `labels` исключает всё вне G ∩ V ∩ K.
  `available_fraction` делит размер пересечения на H×W. `recall_small` относится
  к заданному малому изменению. При пропуске опоры методом строгая оценка
  недоступна, размер потери виден в `lost_*_pixels`. Метрика без знаменателя
  имеет `null` в JSON, пустое поле CSV и причину.
- В отдельной диагностике D сетка 8×12 и правило RGB-DIFF ≥ 0,5. Ожидаются
  88 геометрических, 84 видимых, 83 оцениваемых пикселя, TP/FP/FN/TN =
  1/1/1/80, F1 = 0,5, FPR = 1/81, recall = 1/2. Старый дефект стабилен.
  При полном закрытии TN = 0, FPR и recall не определены.

### Как сверить результаты

`per_pair.csv` содержит 40 строк (2 перехода × 2 метода × 10 уровней).
`summary.json` разделяет матрицу, агрегаты, диагностику D, калибровочные
и искусственные X1-карты. `thresholds.json` указывает исходные единицы.
Из строки по `unit_id` откройте `units/<unit_id>.json` и сверяйте
`artifact_sha256` карты. По `pair_id` найдите оригинал в
`experiment_contract.json → pairs`. RGB имеет форму H×W×3, остальные карты
H×W, индексация `[y,x]`, срезы полуоткрытые. Хеши отдельных массивов считаются
по байтам в порядке C. `run.json` хранит версии, хеш конфигурации, статус и
контрольные суммы. `cost` относится к указанному режиму. Время дано в секундах,
пиковый RSS процесса в байтах. Расходы реального переноса неизвестны.

`summary.json → history` показывает состав входов без обучения и временной модели.
На чистой сетке t2→t3 полная история допускает пару, t2/t2/t2/t3, хронологию
t0/t1/t2/t3, перестановку t1/t0 и удаление по одной ранней дате. Момент ответа t3.
В прошлое допускаются только наблюдения до t2, доступные к t3. Последняя пара,
хеши геометрической и целевой опоры общие для всех вариантов перехода.
Одна из двух диагностических пар короткая, история для неё неприменима.
Сравниваемое подмножество задано `common_pair_ids`. При повторе в новом
каталоге сравните численные строки, массивы с учётом NaN и состав историй,
исключив ID запусков и затраты. Эту сверку делает тест в `test_real_robustness_run`.
