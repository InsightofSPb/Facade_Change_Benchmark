# Facade Change Benchmark

Исследование изменений исторических фасадов: исходные RGB и архивы →
совмещение → карты состояния и изменения → история → ответ с показанными
свидетельствами. Реальные данные, веса и результаты хранятся локально.

Научный план — [master-map от 2026-11-17](docs/2026-11-17_dissertation_research_master_map.md):
D — данные, X — внешний перенос, V — визуальные методы, R — агентский RAG.
Карта содержит планы и гипотезы; их наличие не означает реализованный метод.
[Указатель компонентов и проверок](docs/2026-10-24-main-workflow.md) ведёт от
операции к владельцу кода, конфигурации и одной подробной инструкции.

## Пять рабочих сценариев

Команды выполняются из корня checkout в существующей среде проекта.
Для новой Cloud-среды зависимости и CPU-проверка: `bash scripts/setup_cloud.sh`.
Исследовательскую среду владельца не переустанавливайте.

1. **Проверить RGB-путь на CPU без данных и весов.** Три процедурных наблюдения,
   настоящий SIFT/SSIM/LZMA, история и HTML:

   ```bash
   python -m facade_change workflow agentic smoke --kind cpu --out runs/2026-11-17-cpu-001
   ```

   Для метрик RGB-DIFF/SSIM на подготовленном контролируемом наборе:
   `python -m facade_change workflow benchmark synthetic --dataset-run /absolute/path/to/h0h1-run --methods rgb_diff ssim --out runs/2026-11-17-baseline-001`.
   [Подготовка и ожидаемые артефакты](docs/2026-10-24-main-workflow.md#rgb-baseline).

2. **Подготовить данные или обучить сегментацию.**
   `python -m facade_change workflow prepare --help` и
   `python -m facade_change workflow train segmentation --help`.
   [Сравнение четырёх методов и ручной отбор в галерее](#совмещение-фасадов-в-wsl).
   [Метрики и параметры совмещения](docs/2026-10-03_alignment_comparison.md).
   [Данные, split и сегментация](docs/2026-10-24-main-workflow.md#данные-и-сегментация).
   Обучение — отдельный явный шаг.

3. **Сравнить пары и истории.**
   `python -m facade_change workflow benchmark real --help`;
   для сохранённых признаков и экспериментов истории —
   `python -m data_analysis history-scenarios --help`.
   [Истории и оценка](docs/2026-10-24-main-workflow.md#истории-и-оценка).

4. **Проверить агентские инструменты и показ evidence.**
   `python -m facade_change workflow agentic --help` объединяет существующие
   pair, QA, WWW и inspection-команды. Полный офлайн-пример с подставной
   моделью: `python -m facade_change workflow agentic www demo --out runs/2026-11-17-www-demo-001`.
   [Инструменты, поиск и ответы](docs/2026-10-24-main-workflow.md#агентские-сценарии).

5. **Построить отчёт по сохранённому запуску.**
   `python -m facade_change workflow gallery --help`.
   Для истории: `python -m facade_change workflow gallery real --run /absolute/path/to/history-run --out runs/2026-11-17-report-001`.
   Отчёты и анализ используют явный исходный run.

`facade workflow ...` после установки эквивалентно `python -m facade_change workflow ...`.
`workflow --dry-run STAGE TASK ...` печатает маршрут и аргументы без запуска
backend; проверка данных и моделей выполняется его `check`/`preflight` или
валидацией перед исполнением. Это просмотр команды, не подтверждение готовности.
Каждому новому запуску нужен новый `--out`; resume доступен лишь у поддерживающего
его backend. Полного автоматического `workflow run` нет.

## Совмещение фасадов в WSL

### Новый прогон на GPU

Пример для ветки `dev_late_cuda_inference` и готовой среды `facade-geoscd`.
Исходные снимки лежат в `pipeline_full_tests/{train,val,test}`. Проверьте
свободную память и процессы через `nvidia-smi`. Если найдено несколько
манифестов набора из 402 фото или нет ни одного, укажите по запросу
полный путь WSL к проверенному `prepared/manifest.json` без кавычек.

```bash
cd "$HOME/Facade-VAL-CUDA" && \
git pull --ff-only origin dev_late_cuda_inference && (
  root="$HOME/Facade_Change_Benchmark"
  manifests=("$root"/runs/*-dataset-402/prepared/manifest.json)
  if [[ ${#manifests[@]} == 1 && -f "${manifests[0]}" ]]; then
    catalog="${manifests[0]}"
  else
    read -r -p 'Путь WSL к manifest.json: ' catalog
  fi
  out="$root/pipeline_full_tests/alignment/$(date +%Y-%m-%d-%H%M%S)-all"
  rc=0
  "$HOME/miniconda3/envs/facade-geoscd/bin/python" -s -B -u -m facade_change workflow prepare align-all \
    --input-dir "$root/pipeline_full_tests" --catalog "$catalog" \
    --setup-matchers --pair-policy first-anchor --device cuda:0 \
    --out "$out" || rc=$?
  (( rc == 0 || rc == 2 )) || exit "$rc"
  explorer.exe "$(wslpath -w "$out/comparison.html")"
)
```

Каждый поздний снимок совмещается с самым ранним для того же вида фасада.
Скрипт сравнивает SIFT, LoFTR, SuperPoint + LightGlue и геометрию GeoSCD
для каждой пары. Нейросети работают на CUDA, SIFT на CPU. Все вычисленные
варианты участвуют в сравнении, включая варианты с предупреждениями.
Итоговый метод для каждой пары выбирает человек.

### Пересобрать галерею и продолжить проверку из JSON

В WSL вставьте путь к файлу **Export review**. Подходит и «Копировать как путь»
в Проводнике Windows. Команда найдёт соответствующую папку `*-all` по ключу
из JSON и откроет новую галерею рядом с ней. Модели не запускаются, метрики
берутся из исходного прогона. Его файлы и исходный JSON сохраняются без изменений.

```bash
cd "$HOME/Facade-VAL-CUDA" && \
git pull --ff-only origin dev_late_cuda_inference && (
  base="$HOME/Facade_Change_Benchmark/pipeline_full_tests/alignment"
  py="$HOME/miniconda3/envs/facade-geoscd/bin/python"
  read -r -p 'Путь к JSON из Export review (Windows или WSL) > ' review
  review="${review//\"/}"
  [[ "$review" == /* ]] || review="$(wslpath -u "$review")" || exit 1
  key=$("$py" -s -B -c 'import json, sys; print(json.load(open(sys.argv[1]))["key"])' "$review") || exit 1
  summary=$(grep -lF -- "$key" "$base"/*-all/summary.json | sort -r | head -n 1)
  [[ -n "$summary" ]] || { echo "Не нашёл исходный прогон для этого JSON"; exit 1; }
  out="$base/$(date +%Y-%m-%d-%H%M%S-%N)-review"
  "$py" -s -B -u -m facade_change workflow prepare align-all \
    --from-run "${summary%/*}" --review-only --review-file "$review" --out "$out" && \
  explorer.exe "$(wslpath -w "$out/comparison.html")"
)
```

Фильтр **Different from suggestion** показывает расхождения с рекомендацией,
**GeoSCD chosen** — пары с выбранным GeoSCD, **Pending** — оставшиеся пары.
После правок снова нажмите **Export review**. Для создания сессии из итогового
JSON используйте `--review-file` без `--review-only`, как показано ниже.

### Обновить галерею готового прогона без запуска моделей

Для старого прогона с пятью столбцами укажите исходную папку `Run` с
`run.json`, `results.csv` и `homographies/`. Команда пересчитает метрики
для четырёх методов и откроет новую галерею. Исходная папка останется без изменений.
Флаг `--review-only` пропускает пересчёт, поэтому для перехода со старой версии
его нужно опустить.

```bash
cd "$HOME/Facade-VAL-CUDA" && \
git pull --ff-only origin dev_late_cuda_inference && (
  read -r -p 'Исходная папка Run в WSL: ' run
  run="${run%/}"
  out="$(dirname "$run")/$(date +%Y-%m-%d-%H%M%S)-quality"
  rc=0
  "$HOME/miniconda3/envs/facade-geoscd/bin/python" -s -B -u -m facade_change workflow prepare align-all \
    --from-run "$run" --out "$out" || rc=$?
  (( rc == 0 || rc == 2 )) || exit "$rc"
  explorer.exe "$(wslpath -w "$out/comparison.html")"
)
```

### Галерея и ручной отбор

Сохраните путь из строки `Run:`. Галерея открывается и при коде 2, когда
отдельные методы завершились с ошибкой или недоступны. Если браузер
не открылся, откройте файл из строки `Comparison:`. В новом прогоне это
`<Run>/comparison.html`. Суффикс `-quality` по умолчанию получает отдельный
[пересчёт метрик без запуска моделей](docs/2026-10-03_alignment_comparison.md#таблица-качества-для-четырёх-методов).

Для каждой пары все четыре столбца показывают полный опорный кадр в одном
масштабе. Сверху расположено наложение, снизу — абсолютная разность RGB.
Серые поля на наложении показывают область без перекрытия у данного метода.
Щелчок по изображению открывает увеличенную версию в тех же границах.

1. Нажмите **Go to manual review**. Фильтр **Gate warnings** покажет пары
   с предупреждениями. В жёлтом блоке видны значения и нарушенные пороги.
   В **Open details** проверьте совпадение окон, карнизов и углов по всему фасаду.
2. **Confirm** подтверждает рекомендацию, **Use this** выбирает другой результат.
   Выбранный вариант считается пригодным. Предупреждение не мешает его выбрать.
3. **Usable** отмечает пригодную альтернативу без включения в выборку.
   **Reject** отмечает плохой результат. Пропущенные варианты остаются без оценки.
   **Exclude pair** исключает всю пару из выборки.
4. Нажмите **Export review** и сохраните JSON. Для продолжения в браузере
   есть **Import review**. Сохраняйте исходную папку `Run` вместе с геометрией.

Чтобы создать сессию и увидеть сводку проверки порогов, выполните команду
и вставьте оба пути WSL без кавычек. Всегда указывайте исходную папку `Run`,
в том числе после пересчёта в соседнюю папку `-quality`. Файл из Windows
укажите через `/mnt/c/…` или `/mnt/d/…`.

```bash
cd "$HOME/Facade-VAL-CUDA" && (
  read -r -p 'Папка из строки Run: ' run
  read -r -p 'Путь WSL к файлу Export review (.json): ' review
  "$HOME/miniconda3/envs/facade-geoscd/bin/python" -s -B -u -m facade_change workflow prepare align-all \
    --from-run "$run" --review-file "$review"
)
```

Путь из строки `Reviewed session:` можно передать в `--alignment-session`.
В выборку входят только явно выбранные варианты. В `review.csv` записаны
результаты проверок и ручные оценки. В `summary.json` поле `gate_audit`
показывает, сколько вариантов с предупреждениями и без них признано
пригодными, непригодными или осталось без оценки. Для экспорта кропов
сохраняются [требования к разбиению по зданиям](docs/2026-10-03_alignment_comparison.md#применение-ручного-отбора).

## Работа с кодом

Начните с [AGENTS.md](AGENTS.md), затем выберите строку
[указателя компонентов](docs/2026-10-24-main-workflow.md).
Полный CPU suite: `python -s -B -m unittest discover -s tests -v`.
CPU fixtures проверяют исполнение и контракты; качество моделей на реальных
зданиях требует отдельного эксперимента.

[Аудит и проверка dev_late от 2026-11-17](docs/2026-11-17-dev-late-audit.md)
фиксирует исходные SHA, переносы и ограничения. Исторические документы сохраняют
протоколы своих запусков; текущие маршруты выбираются через указатель компонентов.
