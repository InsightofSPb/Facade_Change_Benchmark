# Независимое сравнение совмещений, 2026-10-03

## Все методы одним запуском на GPU · 2026-12-27

Из корня актуального checkout используйте Python из готовой среды
[`facade-geoscd`](2026-10-04_geoscd_and_crop_preparation.md) с CUDA PyTorch и Kornia.

```bash
"$HOME/miniconda3/envs/facade-geoscd/bin/python" -s -B -u -m facade_change workflow prepare align-all \
  --input-dir "$HOME/Facade_Change_Benchmark/pipeline_full_tests" \
  --setup-matchers --pair-policy first-anchor --device cuda:0
```

Параметр `--setup-matchers` проверяет импорт Kornia. Если в среде отсутствует
[нужная версия CVG LightGlue](https://github.com/cvg/LightGlue/tree/5a650c444718caffc2669dc0094cde908f42dd73),
команда один раз загружает её исходники через Git в `~/.cache/facade-change/`
и сверяет SHA-256 файлов перед импортом. Пакеты Conda и версия LightGlue
для отдельного процесса GeoSCD остаются без изменений. LoFTR и SuperPoint
с LightGlue загружаются на GPU до первой пары и используются повторно.
Ошибка загрузки останавливает запуск. В журнале `Ready` означает загрузку
модели, а `forward on cuda:0` подтверждает устройство по выходным тензорам.
Без этого флага команда работает с установленными пакетами и сохраняет
частичные результаты при недоступности метода.

Команда читает фотографии из текущих каталогов `train/`, `val/` и `test/`.
Идентификаторы здания, вида, снимка и год определяются по SHA-256 из единственного
`*-selection.csv`. Если вы добавили фотографии, передайте
`--catalog /path/to/prepared/manifest.json` с проверенными метаданными
всего набора. Программа не использует маски или баллы отбора. Перенос здания
целиком отражается в `original_split` и `split` только для этой диагностики.
Исходное разбиение сохраняется. Пересечение зданий, видов или копий между
папками, неизвестный снимок или неоднозначный хеш останавливают запуск.

По умолчанию каждый более поздний снимок совмещается с первой опорой своего
вида. Для соседних лет укажите `--pair-policy adjacent`, для всех сочетаний
разных лет — `--pair-policy all`. Все пять вариантов получают одинаковые пары.
Лимит по умолчанию отсутствует. Для проверки одного перехода есть
`--split val --limit 1`.

| Метод | Где выполняется |
|---|---|
| SIFT | OpenCV на CPU |
| LoFTR | CUDA |
| Каскад | SIFT, при отказе или непрохождении порогов — LoFTR на CUDA |
| SuperPoint + LightGlue | Обе модели на CUDA |
| GeoSCD geometry | VGGT на CUDA в отдельном процессе, без SAM |

Веса ищутся в `--weights-dir`, соседнем с выборкой каталоге `models/`,
`/mnt/d/FacadeModels/weights` и в кеше Torch. Для SuperPoint и LightGlue
действуют проверенные хеши версии `v0.1_arxiv`. Свои пути можно задать
через `--checkpoint` (LoFTR), `--lightglue-config` и `--vggt-checkpoint`.
Для [GeoSCD](2026-10-04_geoscd_and_crop_preparation.md) используются
`~/GeoSCD-facade` и соседняя среда Conda `facade-geoscd`, а при её отсутствии
текущий Python. Пути меняются через `--geoscd-root` и `--geoscd-python`.
Автозагрузки весов нет. При отсутствии CUDA команда завершается до расчётов.

Результат появляется в новом каталоге `alignment/<дата-время>/` внутри выборки
или по явному пути `--out`. Откройте `comparison.html` для просмотра наложений
и разностей. В `results.csv` есть имена файлов, выбранный метод, устройство,
статус, перекрытие, ошибка репроекции и причины сбоев. Подробные результаты
лежат в `homographies/` и `dense/`. Для GeoSCD отметка `computed_needs_review`
означает, что проекция рассчитана и требует проверки. Геометрические пороги
гомографий к ней не применяются.

Код выхода 0 означает завершение без замечаний автоматики, 2 — наличие
отклонений, ошибок или недоступных методов, 1 — ошибку запуска или проверки
данных. Код 130 означает прерывание пользователем.

## История первых сравнений · 2026-10-03

На компьютере владельца завершён аудит COCO из 361 изображения: все файлы готовы,
282 наблюдения имеют подтверждённые метаданные, 79 исключены из временных пар
из-за отсутствия вида/года. Подготовлены 210 соседних временных пар. Две аннотации
с сохранённым area <= 0 исключены в рабочей копии; осталось 17596 аннотаций.

Первый gold-запуск создал reviewed-разбиение, затем был прерван во время кропов.
SIFT прошёл геометрические пороги на первых трёх парах. На Antonenko8 каскад
отклонил SIFT из-за пересечения проективного горизонта с изображением, а LoFTR
завершился ошибкой запроса памяти с неиндексированным устройством cuda.
Это частичный запуск, а не законченная проверка качества на всех фасадах.

После уточнения владельца политика по умолчанию изменена на first-anchor:
каждый поздний снимок совмещается напрямую с самым ранним пригодным снимком
того же view_id. Ранний снимок выбирается среди изображений текущего COCO.
При нескольких снимках самого раннего года опора выбирается стабильно по
очищенному имени, затем SHA-256; числовой COCO ID на выбор не влияет.
Все наблюдения сохраняются в манифесте и разбиении, одногодичные временные
пары не создаются. Старый adjacent остаётся доступным явно.

Для следующего запуска пересобираются только пары из уже созданного
prepared/manifest.json с previous-split на текущий gold split.json.
Назначения зданий и исходный gold-состав сохраняются, RGB не декодируются.
SIFT и LoFTR запускаются независимо на одинаковых новых парах с одинаковыми
порогами и пределом grayscale-прокси. Полноразмерные RGB получаются из оригиналов.
Папки методов разделены: sift/pair-*/ и loftr/pair-*/. Галерея и таблица общие.
Дополнительные кропы и контролируемые варианты на этом этапе не создаются.

LoFTR разрешает cuda в текущий cuda:N до запроса памяти и переноса модели.
Явный индекс не меняется, автоматического перехода на CPU нет. Регрессия
проверяется без GPU с имитацией старого CUDA API; реальный повторный CUDA-прогон
предстоит выполнить владельцу. Веса и среда не обновляются.

В отчёте сохраняется число прошедших геометрические пороги, отклонённых,
ошибочных и не начатых пар по методу, с общим знаменателем выбранных пар.
Дополнительно считаются пары, где пороги прошли оба метода, только SIFT,
только LoFTR или ни один. Пары с незавершённой попыткой выделяются отдельно.
Число соответствий и inliers каждой попытки остаётся в results.csv.
Отчёт обновляется во время расчёта; итоговое плотное совмещение требует
визуальной проверки. Эти количества не измеряют качество обнаружения изменений.

Третий самостоятельный подход из плана — GeoSCD. В проекте есть описание его
назначения, но нет адаптера или результатов пробного запуска. Он не включён
в текущую команду. После двух независимых прогонов сравниваем результаты и
выбираем геометрию для кропов, сохраняя ранее созданное разбиение.

Если поздний кадр шире раннего, объединённый холст сохраняет дополнительную
область в source_rgb.png и отмечает её в source_only.png. В опорном RGB на
этом месте нет наблюдения: нулевое заполнение помечено reference_support.png.
Временные оценки рассчитываются только на overlap.png; вне него residual
равен нулю, а числовая RGB-разность — NaN. В overlay дополнительные области
показаны серым; checkerboard сохраняет видимую часть позднего кадра.
Кропы для парного сравнения требуют не менее 80% общего поддержанного поля;
полностью source-only кропы пока не экспортируются. Сохранённый холст и
reference_to_canvas рассчитываются для каждой пары отдельно; общий атлас
всей последовательности не создаётся.

## CD-009 · Сравнение регистраций, 2026-12-21

У `align` по умолчанию остаётся `sift`, у `batch` — `sift loftr cascade`.
Каскад пробует SIFT, затем при необходимости LoFTR. Новый метод
`superpoint_lightglue` выбирается явно. Он не участвует в автоматическом
выборе кропов или сессий. Политика first-anchor, PREVIOUS и назначения split
сохраняются. Для каждой команды нужен новый приватный каталог вывода.

### Протокол и автономные проверки

Все методы получают исходный RGB без масок повреждения и общий grayscale proxy
до 1024 пикселей по длинной стороне. Alpha определяет допустимую опору.
У [SuperPoint](https://arxiv.org/abs/1712.07629) заданы `origin=center`,
`max_num_keypoints=2048`, `extract(..., resize=None)`. У
[LightGlue](https://openaccess.thecvf.com/content/ICCV2023/papers/Lindenberger_LightGlue_Local_Feature_Matching_at_Light_Speed_ICCV_2023_paper.pdf)
используются дескрипторы размерности 256, `flash=False`, `scores > 0.1`.
Компактные `matches[0]` индексируют исходные точки (x,y) в порядке
image0 = поздний source, image1 = ранняя reference. После проверки индексов
и непрозрачности `align` один раз возвращает обе сетки в native через
фактические размеры и сдвиг центра пикселя. Сохраняются USAC_MAGSAC
(3 px, seed 42), расширенный холст до 50 млн пикселей и стороны 16000,
порог 30 инлаеров, доля 0.2, обе оболочки от 0.1 и перекрытие от 0.2.

В подготовленной CPU-среде из корня проекта с заблокированной сетью выполните

```bash
PYTHONPATH=tests python -s -B -m unittest -v \
  tests.test_core.GeometryTests \
  tests.test_core.DataTests.test_end_to_end_sift_known_geometry_and_provenance \
  tests.test_batch.BatchTests tests.test_batch.ComparisonCountsTests \
  tests.test_alignment_session.AlignmentSessionTests.test_session_rejections_are_authoritative_and_rankings_do_not_change_selection \
  tests.2026-12-21_registration.AdapterTests \
  tests.2026-12-21_registration.RegistrationTests \
  tests.test_cuda_device.CUDADeviceTests \
  tests.test_core.DataTests.test_pair_requires_review_same_view_and_forward_time \
  tests.test_core.DataTests.test_changed_input_records_failure
```

Веса и реальные снимки этим тестам не нужны. Тестовые двойники создаются
только в тестах. В рабочей конфигурации такого режима нет.

### Приватный обмен с GEO-004

Проверка `p1` создаёт вход с настоящими хешами синтетических файлов. Её
можно выполнить без GEO. Для проверки стыка на объединённом дереве передайте
GEO исходный `pairs.json` вместе с полученным `cd/registration.json`.

```bash
umask 077
d=$(mktemp -d)
PYTHONPATH=tests python -s -B - "$d" <<'PY'
from importlib import import_module
from pathlib import Path
import sys
import_module("2026-12-21_registration").make_p1(Path(sys.argv[1]))
PY
python -s -B -m facade_change batch --geo-pairs "$d/pairs.json" \
  --media-root "$d/media" --methods sift --limit 0 --device cpu --out "$d/cd"
```

Для `osm/way/11`, `wall-a`, `local:early` → `local:late` заданы 1 января
2019 и 2023 в 00:00:00Z для обоих времён, срез 2026-12-21T00:00:00Z.
Поздний кадр сдвинут на (+3,+2), обратное отображение даёт (−3,−2).
Ожидается 253 × 190 = 48 070 общих пикселей из 49 152. Для точных
тестовых соответствий предел ошибки на четырёх отложенных точках 0.01 px.

Для файла, записанного GEO, команда CD выглядит так

```bash
python -s -B -m facade_change batch --geo-pairs /private/geo/pairs.json \
  --media-root /private/media --methods sift --limit 0 --device cpu \
  --out /private/runs/2026-12-21-geo-cd-001
```

* Вход UTF-8 `geo-cd-pairs-v1` содержит `registry_sha256`, UTC `as_of`
  и `pairs`, отсортированные по уникальному `pair_id`. В строке нужны также
  `registry_id`, `wall_candidate_id`, `reference`, `source`. Кадр содержит
  `image_id` с префиксом провайдера, `captured_at`, `available_at`, `path`
  и `sha256`. Хеши записываются строчными hex-цифрами. Входной хеш реестра
  сохраняется как переданный GEO. Проверка самого реестра остаётся у GEO.
* Указывайте UTC-момент или включительные границы, например
  `{"start":"2019-01-01T00:00:00Z","end":"2019-12-31T23:59:59Z"}`.
  Конец съёмки ≤ начало доступности, конец доступности ≤ срез,
  конец ранней съёмки строго раньше начала поздней. Не подставляйте
  условную дату вместо интервала. Все строки, пути под корнем, байты и
  тождества кадров проверяются до первого метода. Лимит по умолчанию 3,
  `--limit 0` обрабатывает весь файл. Кропы и временной отбор отключены.
* В `registration.json` схема `geo-cd-registration-v1`, `pairs_sha256` от
  **точных байтов** входа и `results` с ключом (`pair_id`, `method`).
  Отсутствующая строка ожидает обработки. У `completed` проверьте
  `quality_passed` и `reason`, матрицу `source_to_reference`, `overlap_pixels`,
  `reference_pixels` и обе `*_inlier_hull_fraction`. При `unavailable` или
  `failed` итоговые измерения равны `null`, частичные сохраняются в попытках.
  Проверяйте `registration_sha256` и `artifact_sha256` в `run.json`.
  Передача ограничена приватным контуром. Геометрия не подтверждает стену.

### Независимая оценка

`batch` выбирает временные пары и вычисляет SHA-256 по одним и тем же
байтам манифеста. Перед каждым методом проверяется файл, а для обеих ролей
сверяются сохранённые наблюдения, включая split, здание, вид, даты, ID и
хеши снимков. При смене манифеста начните новый запуск в другом каталоге.

Пока в `run.json` стоит `verifying`, проверка ещё идёт. Перед публикацией
`evaluation.json` пакет сверяет файлы с исходными записями методов и итоговым
индексом, включая запуск одного SIFT. Для GEO проверяются также входные пары
и точные байты `registration.json`. При расхождении команда возвращает код 1,
в `run.json` остаются `failed` и путь к проблемному файлу. Сохранившиеся
дочерние результаты доступны для диагностики. Отсутствие весов у метода
со статусом `unavailable` по-прежнему допускает завершение пакета с кодом 2.

После регистрации `batch` пишет `rgb_diff.json`. Для двух и более прошедших
методов пересекаются области overlap на исходной сетке опоры с учётом
`reference_to_canvas` каждого холста. Сохраняются маска `common-*.png`,
число пикселей, доля непрозрачной опоры и среднее фиксированного
`rgb_diff` (средняя по каналам абсолютная разность / 255). Вне пересечения
score остаётся NaN. Для пустого пересечения или недостатка методов оценки
равны `null`. Порог и выбор регистрации от этой метрики не зависят.

Параметр `--judgments /private/review.json` у `batch` подключает независимый
файл только после завершения геометрии. Для диагностики укажите SHA-256
исходного файла пар, для временного сравнения — SHA-256 подготовленного
манифеста и ключи из `selected_pairs.json`. Пример для синтетического `p1`

```bash
python -s -B - "$d" <<'PY'
from pathlib import Path
import sys
from facade_change.io import sha256, write_json

root = Path(sys.argv[1])
write_json(root / "review.json", {
    "schema": "cd-registration-review-v1", "pairs_sha256": sha256(root / "pairs.json"),
    "reviews": [{"pair_id": "p1", "identity": "positive",
                 "landmarks": [{"source": [25, 27], "reference": [22, 25]},
                               {"source": [210, 43], "reference": [207, 41]},
                               {"source": [129, 157], "reference": [126, 155]}]}],
})
PY
python -s -B -m facade_change batch --geo-pairs "$d/pairs.json" \
  --media-root "$d/media" --methods sift cascade --limit 0 --device cpu \
  --judgments "$d/review.json" --out "$d/reviewed"
```

`identity` принимает `positive`, `negative`, `unresolved`. Пропуски остаются
неразрешёнными. Необязательное `case` отмечает сложные случаи из постановки
[Doppelgangers](https://openaccess.thecvf.com/content/ICCV2023/papers/Cai_Doppelgangers_Learning_to_Disambiguate_Images_of_Similar_Structures_ICCV_2023_paper.pdf)
— другая стена того же дома (`same_house`), похожий сосед (`similar_neighbour`),
другой повторяющийся пролёт (`different_bay`) или `other`.
Отложенные `landmarks` размечаются независимо на нативных кадрах (x,y).

В `evaluation.json` по каждому зданию и методу даны числители и знаменатели
для принятых среди проверенных положительных и отрицательных пар.
Второе отношение измеряет ложные принятия. Недоступные методы и ошибки
учитываются отдельно и сохраняют проверенные пары в знаменателе. При пустом
знаменателе соответствующая доля равна `null`. Без суждений обе доли равны
`null`. В `cases` ошибки отложенных ориентиров выражены в пикселях опоры.
Остатки инлаеров, использованных при оценивании H, остаются в диагностике.

### Только дома после отдельного согласования VAL

Используйте отдельную CPU-среду и проверенные локальные колёса. Пример
совместимого набора для проверки дома — Python 3.12, torch 2.6.0+cpu,
torchvision 0.21.0+cpu, kornia 0.8.1, numpy 2.2.6, Pillow 11.3.0,
opencv-python-headless 4.12.0.88. В приватном lock-файле закрепите также
транзитивные зависимости, packaging, matplotlib, tqdm, setuptools и wheel
с SHA-256. Устанавливайте только один вариант OpenCV. Для LightGlue используйте
чистую локальную копию [проверенной ревизии](https://github.com/cvg/LightGlue/tree/5a650c444718caffc2669dc0094cde908f42dd73).
Сначала проверьте происхождение и условия использования кода и обоих файлов
весов. Подставьте проверенные пути. Эти команды не выполнялись в Cloud.

```bash
set -eu
umask 077
python3.12 -m venv /private/venvs/cd009
. /private/venvs/cd009/bin/activate
export PIP_NO_INDEX=1
python -m pip install --find-links /private/wheels --require-hashes -r /private/cd009.lock
src=/private/src/LightGlue
test "$(git -C "$src" rev-parse HEAD)" = 5a650c444718caffc2669dc0094cde908f42dd73
test -z "$(git -C "$src" status --porcelain)"
python -m pip install --no-deps --no-build-isolation "$src"
python -m pip freeze
free -h
```

Пример создания локального конфига ниже требует двух SHA-256 из независимо
проверенной описи релиза `v0.1_arxiv`. Задайте их в `SP_SHA256` и `LG_SHA256`.
Сверьте также локальный LoFTR с описью. Не принимайте вычисленный хеш
непроверенного файла за эталон.

```bash
python -s -B - <<'PY'
import json
import os
from pathlib import Path
from facade_change.io import sha256

config = {"revision": "5a650c444718caffc2669dc0094cde908f42dd73"}
for role, name, variable in [
    ("detector", "superpoint_v1.pth", "SP_SHA256"),
    ("matcher", "superpoint_lightglue.pth", "LG_SHA256"),
]:
    path = Path("/private/weights") / name
    if sha256(path) != os.environ[variable]:
        raise ValueError(f"Wrong {role} checkpoint")
    config[role] = {"path": str(path), "sha256": os.environ[variable]}
with open("/private/2026-12-21-lightglue.json", "x", encoding="utf-8") as handle:
    json.dump(config, handle, indent=2)
PY
sha256sum /private/weights/loftr.ckpt /private/prepared/manifest.json \
  /private/2026-12-21-lightglue.json
python -s -B - <<'PY'
from importlib import import_module
m = import_module("facade_change.2026-12-21_lightglue")
adapter = m.SuperPointLightGlue("/private/2026-12-21-lightglue.json", "cpu")
print(adapter.metadata)
PY
```

Проверку загрузки проводите офлайн. Сверяются исходники импортируемых модулей
и байты обоих state_dict. SuperPoint получает локальное состояние только
в области своего конструктора, LightGlue создаётся с `features=None`,
`weights=None`. Используются `weights_only=True` и строгая проверка параметров.
Только для проверенного по SHA-256 файла `superpoint_lightglue.pth` из
`v0.1_arxiv` загрузчик исключает девять констант `log_assignment.0.r` …
`log_assignment.8.r`. В выбранной версии `MatchAssignment` они не используются.
Их имена сохраняются в `matcher.ignored_matcher_keys` в отчёте пары.
Флаги LoFTR `--download-weights` и `--trust-checkpoint` к ним не применяются.
При отсутствии ресурсов метод получает статус `unavailable`.

После проверки версий, устройства, свободной памяти, хешей входов и весов
подставьте **один отдельно одобренный** переход reviewed VAL. В примере 101
— ранняя опора, 102 — более поздний кадр того же вида и здания. Выберите
один вариант запуска. Для отдельного `align` заранее сверьте split вручную.

```bash
python -s -B -m facade_change batch --manifest /private/prepared/manifest.json \
  --split val --pair 101:102 --limit 1 --device cpu \
  --methods sift loftr cascade superpoint_lightglue \
  --checkpoint /private/weights/loftr.ckpt \
  --lightglue-config /private/2026-12-21-lightglue.json \
  --out /private/runs/2026-12-21-cd009-001

python -s -B -m facade_change align --manifest /private/prepared/manifest.json \
  --reference-id 101 --source-id 102 --device cpu --method superpoint_lightglue \
  --lightglue-config /private/2026-12-21-lightglue.json \
  --out /private/runs/2026-12-21-cd009-align-001
```

При ошибке ролей, provenance, H или перекрытия остановитесь. У `batch` код
возврата 2 требует проверки отклонённых, недоступных и ошибочных попыток.
Сверьте `results.json`, дочерние `run.json` (устройство, пик RSS процесса,
время этапов, фактический метод, конфигурация и хеши), `matches.csv`,
`geometry.json` и `comparison.html`. Проверьте совмещение визуально на
нативном масштабе. Для решения о смене каскада нужен заранее фиксированный
набор подтверждённых положительных пар и сложных отрицательных примеров.
Сравните правильные восстановления, ложные совпадения и время. Этот контроль
не даёт оснований менять каскад или запускать финальный TEST.
