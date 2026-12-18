# OVS и семантика после широкого прогона

## S1-006 · Шесть методов на выбранных кадрах

`s1-compare-batch` последовательно выполняет сравнение S1-005 на каждом
указанном исходном RGB. Порядок ID сохраняется. До запуска моделей
проверяются весь список, один split, манифест, назначения зданий и онтология.
Нужны точные уникальные ID из TRAIN или VAL. Не подбирайте кадры, словарь,
пороги или рамки по разметке. Включите GLA-CLIP и оба уточнения с одинаковым
положительным лимитом рамок на класс. Для DINO действует порог 0,50.
Конфликт порога или `current_manifest` блокирует DINO.

### Проверка в Cloud на процедурных кадрах

```bash
python -s -B -m unittest -v \
  tests.test_semantic_adapters.BatchComparisonTests \
  tests.test_semantic_adapters.FrameComparisonTests.test_gla_six_results_controls_and_relabel \
  tests.test_semantic_adapters.FrameComparisonTests.test_gla_missing_and_malformed_keep_five
```

Проверка сопоставляет пакет с двумя отдельными `s1-compare`, включая
хеши RGB и тензора GLA-CLIP, маски, выбор рамок и поклассовые метрики.
Ожидаются 12 результатов. При отказе GLA-CLIP на одном кадре остаются
11. Процедурные примеры проверяют протокол. Совместимость установленных
моделей и качество на реальных фасадах требуют отдельной проверки.

### Дома после принятия S1-006

Для первой домашней сессии по #22 используйте одиночный маршрут S1-005
ниже. Перед пакетным запуском выполните проверку ресурсов и сверку
с исходными моделями, проверьте свободную память GPU. Замените пути и
оба ID на согласованные значения. Для каждого запуска выберите новый каталог.

```bash
python -s -B -m scripts.real_eval.semantic_routes s1-compare-batch \
  --config /private/semantic.json --dataset /private/semantic_crop_index/dataset.json \
  --split val --image-ids 123 456 --include-gla-clip --refine-lposs 2 --refine-yoloe 2 \
  --out /private/runs/2026-12-18-s1-006-001
```

Для отдельной маски добавьте `--valid-mask 123 /private/valid-123.npy`.
Повторите флаг с другим ID и файлом, если маска есть и для второго кадра.
Требуется булев массив H×W на исходной сетке. Для кадра без флага
учитываются непрозрачность и известная разметка. Чёрный RGB допустим.
Область оценки равна `opaque & valid_mask & (packed != 0)`. Пробелы
покрытия метода её не сужают. Аннотации и маски остаются у оценщика.

В `run.json` проверьте конфигурацию, хеши кода, входов и артефактов.
Ход работы записан в `events.jsonl`, сводка — в `batch.json`.

- `frames[].run_path` и `run_sha256` связывают каждую попытку с одиночным
  запуском. Новые попытки лежат в `frames/000001/` и следующих каталогах.
  Пути `methods.*.unit` отсчитываются от каталога этого запуска.
  Проверьте `grid`, `checkpoint_origin_audit`, `coverage.csv`, `metrics.json`,
  оба файла рамок и кэш по инструкции S1-005. При расхождении происхождения,
  покрытия или результатов одиночного запуска остановите расширение выборки.
- `counts` считает кадры, `records` — сохранённые прогнозы. `reused` входит
  в `completed`. Доля ошибок метода равна `failed / requested`.
  Недоступность ресурсов и прерывания показаны отдельно. Затраты методов
  относятся к новым вычислениям. Неизмеренные величины равны `null`.
- `classes` содержит покадровые TP, FP, FN, F1, IoU и покрытие. Для уточнений
  сверяйте `pixel_reach` и `fn_inside_boxes + fn_outside_boxes == fn`.
  Отсутствующая категория отмечена `unsupported_class`. Поддерживаемая
  пустая маска оценивается. При нулевом знаменателе оценка равна `null`,
  причину смотрите в `undefined_metrics` или `undefined_reason`.
- В `per_building` TP, FP и FN суммируются по всем подходящим кадрам
  одного здания до вычисления F1 и IoU. В `per_class` усредняются
  определённые оценки зданий с равными весами. `frame_count` и
  `building_count` показывают объём наблюдений, `defined_frames` и
  `defined_buildings` — вклад в среднее F1 и IoU. Кадры из
  `unknown_building_image_ids` остаются только в покадровых результатах.
- Для каждой из 15 пар берётся пересечение доступных кадров данного класса
  до объединения по зданиям. `paired_by_building` хранит обе оценки
  и разность **правый метод минус левый**. В `paired_differences` показаны
  средние определённых разностей и числа непарных кадров `left_only` и
  `right_only`. Статус `diagnostic_only` обязателен для TRAIN и для
  результатов и сравнений DINO с непроверенным происхождением или
  пересечением обучения с VAL по зданию, виду либо SHA-256 изображения.

Успех даёт `completed` и код 0. Без ресурсов или общей области оценки
получаем `incomplete` и код 2. При сбое worker или нарушении целостности
код равен 1. Прерывание отмечается `interrupted` с кодом 130.

### Продолжение с проверкой родительского запуска

```bash
python -s -B -m scripts.real_eval.semantic_routes s1-compare-batch \
  --config /private/semantic.json --dataset /private/semantic_crop_index/dataset.json \
  --split val --image-ids 123 456 --include-gla-clip --refine-lposs 2 --refine-yoloe 2 \
  --resume-from /private/runs/2026-12-18-s1-006-001 \
  --out /private/runs/2026-12-18-s1-006-002
```

Сохраните исходные каталоги и повторите все ранее заданные `--valid-mask`.
Полностью проверенные кадры остаются по прежним путям. Повторяются
незавершённые и устаревшие вычисления. Проверяются конфигурация, словарь,
код (включая `robustness_run.py`), ресурсы моделей, геометрия, массивы входа
и SHA-256 артефактов. Изменение разметки требует новой оценки. Ключ
нативного прогноза не включает разметку и маску оценки. При повреждении
архива кадр пересчитывается в новом каталоге, а нарушение целостности
остаётся в отчёте с кодом 1 даже при успешном пересчёте.

## S1-005 · GLA-CLIP на одном исходном RGB

Флаг `s1-compare --include-gla-clip` добавляет самостоятельный результат
S1.12 (`gla_clip`). При обоих флагах уточнения ожидаются шесть результатов.
Без нового флага сравнение пропускает GLA-CLIP, даже если в JSON есть
его ресурсы. В парных маршрутах и при уточнении рамок он не участвует.
Отдельный процесс загружается после LPOSS и завершается до текстового
и геометрических запросов SAM3. Правила DINO, LPOSS и YOLOE описаны ниже.

### Зафиксированный вариант

За основу взят вариант VOC20 без порога из работы Lee et al.
*Looking Beyond the Window*. Проверены [команда авторов](https://github.com/2btlFe/GLA-CLIP/blob/63d674626cb1ddc566e3177b9cb5b2dc7a212158/predict.sh),
[настройки запуска](https://github.com/2btlFe/GLA-CLIP/blob/63d674626cb1ddc566e3177b9cb5b2dc7a212158/eval.py#L87-L120),
[вариант изображения](https://github.com/2btlFe/GLA-CLIP/blob/63d674626cb1ddc566e3177b9cb5b2dc7a212158/configs/cfg_voc20.py)
и [сегментатор](https://github.com/2btlFe/GLA-CLIP/blob/63d674626cb1ddc566e3177b9cb5b2dc7a212158/gla_clip_segmentor.py).
Используем только модель. Вместо классов VOC20 передаём зафиксированные
фразы `vocabularies.domain`. Датасеты авторов, цикл тестирования, пути к
кадру и аннотациям не нужны.

| Параметры | Значения |
|---|---|
| Модели | Встроенный в GLA-CLIP `open_clip`, OpenAI ViT-B/16, DINO ViT-B/8, FP16, без FARE |
| Из `predict.sh` | `CLIP_type=ProxyCLIP`, включены `KV_token_extension`, `proxy_sim`, `token_norm`, `dynamic_beta`, `dynamic_gamma` |
| Изменения относительно значений по умолчанию в `eval.py` | `mini_iters=2` вместо 5, `initial_crit_pos=0.6` вместо 0.55, `beta_alpha=0.3` вместо 0.2, `gamma_alpha=30` вместо 1 |
| Остальные настройки | `lbl_size=(28,28)`, `smoothing=False`, `beta=1.2`, `gamma=3`, `temperature=1`, `cutting_hp=0`, `logit_scale=40`, `prob_thd=0` |

1. Входом служит RGB uint8 без поворота EXIF. Сохраняем пропорции при
   масштабировании OpenCV с билинейной интерполяцией. Ограничения составляют
   2048 по длинной и 336 по короткой стороне, округление через `int(n+0.5)`.
   Порядок каналов уже RGB, поэтому пропускаем преобразование BGR → RGB.
   До передачи тензора NCHW вычитаем (122.771, 116.746, 104.094) и делим
   на (68.501, 66.632, 70.323). Нормализация ветки DINO остаётся авторской.
2. Один вызов `predict` с `SegDataSample`, исходным `ori_shape` и нейтральным
   `img_path=frame.png`. Внутри `forward_kv_expansion` берёт окна 224×224
   с шагом 112, сдвигает последние к правой и нижней границе, дополняет нулями
   до кратности 56 и усредняет логиты перекрытий. Если дополненное окно
   несовместимо с токенами 224×224, останавливаем этот метод. Авторский код
   возвращает логиты на исходную сетку билинейно, `align_corners=False`.
   Внешних кропов и повторного масштабирования маски нет.
3. Для каждого класса создаётся одна строка с разделителем `; `. Повторы,
   разделители в самой фразе, концевые пробелы и переводы строк запрещены.
   Проверяем обратное чтение через `get_cls_idx` и порядок `query_idx`.
   Для каждой фразы используются 80 авторских шаблонов. После softmax по
   запросам авторы берут максимум по синонимам. Готовые оценки из
   `seg_logits.data` сохраняются в float32 без повторного softmax или
   перенормировки. Сумма по классам может быть меньше единицы.
4. Выбирается ровно один класс на пиксель по argmax, при равенстве побеждает
   первый канал словаря. Сверяем с `pred_sem_seg`. Фон не добавляем.
   Такой прогноз не выражает перекрытия классов, сохранённые в разметке.
   Метрики считают на всей известной валидной сетке. Классы за пределами
   словаря остаются `unsupported_class`, неопределённые доли — `null`.

### Офлайн-проверка на CPU

Выполните в готовом окружении из корня репозитория. Для повтора смените
имя каталога в обеих командах Python. Подстановки находятся только в тестах.
Вместо модели внутри изолированного процесса работает сценарный объект
с запретом сетевых вызовов. Действуют подготовка RGB и проверка выхода
адаптера, протокол worker, кеш и оценка S1.

```bash
python -s -B -m unittest tests.test_semantic_adapters tests.test_semantic_remote tests.test_semantic_routes tests.test_semantic_config tests.test_semantic_report -v
python -s -B - <<'PY'
from tests.test_semantic_adapters import FrameComparisonTests
FrameComparisonTests().gla_clip_example('runs/2026-12-18-s1-005-example-001')
PY
python -s -B - <<'PY'
from pathlib import Path
import numpy as np
from scripts.real_eval.robustness_common import read_json, sha256
out = Path('runs/2026-12-18-s1-005-example-001/compare')
run = read_json(out / 'run.json')
assert (run['status'], run['records'], run['grid']['known_pixels']) == ('completed', 6, 22)
for name, expected in run['artifact_sha256'].items():
    assert sha256(out / name) == expected, name
units = [read_json(out / 'units' / (key + '.json')) for key in run['units']]
unit, = [u for u in units if u['segmenter'] == 'gla_clip']
channel, = [r['channel'] for r in unit['head'] if r['category_id'] == 42]
with np.load(unit['cache_artifact']) as arrays:
    assert arrays['scores'].dtype == np.float32 and arrays['covered'].all()
    assert (arrays['predictions'].sum(axis=0) == 1).all()
    print('DEFECT (y,x)', np.argwhere(arrays['predictions'][channel]).tolist())
print('ID 42', next(r for r in unit['metrics'] if r['class_id'] == 42))
PY
```

Пример сохраняет процедурные входы рядом с `compare/`. В нём ожидаются
`run.json`, `resolved_config.json`, `preflight.json`, `events.jsonl`,
`metrics.json`, `coverage.csv`, `per_unit.csv`, `units/`, `cache/` и отдельные
файлы рамок S1-004. Ниже перечислены поля результата GLA-CLIP.

- `head[].queries` связывает запрос с именем, ID и каналом. Поле
  `spatial_protocol.geometry` хранит размеры, масштаб, сетку, общие поля
  `window_pad_lrtb` и проверенный список полуоткрытых `windows_xyxy` на
  масштабированной сетке. Для сопоставления центров используйте
  `(native + 0.5) * scale_xy - 0.5`.
- В NPZ лежат `scores`, `predictions`, `extra__winner` и `covered`.
  В `cache/records/<cache_key>.json` сохранены рецепт, SHA-256 ресурсов,
  исходников, RGB, словаря и нормализованного тензора. До записи кэша
  процесс сравнения заново готовит тензор `float32` NCHW из исходного RGB
  по проверенной геометрии и сверяет хеш типа, формы и байтов с ответом
  worker. Модель обрабатывает окна один раз. Проверенный хеш входит в ключ
  кэша через `spec.model_input_sha256` и совпадает с полем
  `metadata.method_metadata.model_input_sha256`. В `coverage.csv`
  проверяйте `tie_pixels`, `init_seconds`, `elapsed_seconds`, `wall_seconds`
  и `peak_memory_bytes` (пусто, когда измерение недоступно).
- На кадре 4×7 после resize получается 336×588, сетка 2×5. Последнее окно
  `[364,112,588,336)`. Покрыты 28 пикселей, оцениваются 22. Для ID 42
  известные положительные точки (x,y) — (3,1) и (1,2), прогноз на этой
  области — (3,1) и (4,1). Получаем TP/FP/FN = 1/1/1, F1 = 1/2 и IoU = 1/3.
  В отдельном тесте синим отмечен правый нижний угол. Для ID (17,17,42)
  вероятности (0.30,0.25,0.45) дают оценки (0.30,0.45) и победителя 42.

### Отдельно дома после разрешения · пока не выполнено

Вставьте в `segmenters.gla_clip` объект ниже. Его также можно передать
отдельным JSON через `configure --gla-clip-config /private/gla.json`
при подготовке новой конфигурации. Проверьте, что в итоговом JSON есть
`vocabularies.domain`, DINO, LPOSS, SAM3 и `detectors.yoloe` по инструкциям
ниже. Все пути и ID кадра условны.

```json
{
  "kind": "gla_clip",
  "worker_python": "/private/gla-env/bin/python",
  "source_root": "/private/GLA-CLIP",
  "clip_checkpoint": "/private/weights/ViT-B-16.pt",
  "dino_source_root": "/private/dino",
  "dino_checkpoint": "/private/weights/dino_vitbase8_pretrain.pth",
  "dino_sha256": "<64 hex characters from the trusted weight inventory>",
  "device": "cuda:0",
  "variants": ["domain"],
  "confidence": 0
}
```

- Нужны чистые локальные исходники [GLA-CLIP `63d674626cb1ddc566e3177b9cb5b2dc7a212158`](https://github.com/2btlFe/GLA-CLIP/tree/63d674626cb1ddc566e3177b9cb5b2dc7a212158)
  со встроенными `open_clip/tokenizer.py`, `open_clip/bpe_simple_vocab_16e6.txt.gz`,
  `prompts/imagenet_template.py` и [DINO `7c446df5b9f45747937fb0d72314eb9f7b66930a`](https://github.com/facebookresearch/dino/blob/7c446df5b9f45747937fb0d72314eb9f7b66930a/hubconf.py).
  Веса ViT-B/16 сверяются с SHA-256 из
  [опубликованного URL](https://github.com/2btlFe/GLA-CLIP/blob/63d674626cb1ddc566e3177b9cb5b2dc7a212158/open_clip/pretrained.py#L164).
  Для DINO укажите SHA-256 проверенного ViT-B/8 по доверенной описи.
  В изолированном процессе разрешены только эти два локальных источника.
  Вызов Hub заменяется локальным `dino_vitb8(pretrained=False)` со строгой
  загрузкой state dict через `weights_only=True`.
- В целевом интерпретаторе сверьте версии и пути PyTorch, torchvision,
  MMEngine, MMCV, MMSegmentation, OpenCV и зависимостей из исходников авторов,
  включая `ipdb`, `ftfy`, `regex` и `timm`. Убедитесь, что чистый checkout
  и локальный Python соответствуют записи S1.12 в `preflight.json`.
  Статус `resources_checked` оставляет `compatible=null`.
- Выполните первую команду. При ошибках ресурсов, несовпадении словаря,
  манифеста, контрольных сумм или версии остановитесь. Перед второй
  командой проверьте `nvidia-smi` и свободную память с учётом числа окон.
  Не останавливайте чужие процессы. Выберите один разрешённый TRAIN или VAL кадр.

```bash
python -s -B -m scripts.real_eval.semantic_routes s1-check --preflight \
  --config /private/semantic.json --out runs/2026-12-18-s1-005-check-001
python -s -B -m scripts.real_eval.semantic_routes s1-compare \
  --config /private/semantic.json --dataset /private/semantic_crop_index/dataset.json \
  --split val --image-id 123 --include-gla-clip --refine-lposs 2 --refine-yoloe 2 \
  --out runs/2026-12-18-s1-005-frame-001
```

Если GLA-CLIP недоступен при проверке ресурсов, пять исправных маршрутов
сохраняются, итог — `incomplete`, код 2. Сбой загрузки или некорректный
ответ дают код 1 без публикации прогноза GLA-CLIP. Проверьте причину
в `run.json`, `coverage.csv`, `events.jsonl` и логах worker. Повторяйте
только в новом каталоге.

При `GLA-CLIP model_input_sha256 mismatch` сравнение завершается с кодом 1
и сохраняет результаты исправных методов. Прогноз GLA-CLIP, запись кэша,
метрики классов и парные разности с этим методом отсутствуют. Сверьте
версии и сборки OpenCV и NumPy в обоих окружениях, порядок каналов RGB,
интерполяцию `INTER_LINEAR` и нормализацию. Байты тензоров должны совпасть.

Для независимой сверки запустите на том же одобренном RGB модель из
указанной ревизии напрямую с теми же локальными весами и строками
синонимов. Возьмите настройки VOC20 и флаги из таблицы. Через штатные
`Resize`, `SegDataPreProcessor` и `GLA_CLIPSegmentation.predict` получите
результат для одного `SegDataSample` без GT и цикла тестирования.
Сверьте порядок фраз, `query_idx`, размер и нормализацию тензора, каждое
окно `model_cfg.bbox_list` в порядке (x1,x2,y1,y2) и возврат на исходную
сетку. Сопоставьте `seg_logits.data.float()` с `scores` по каналам
и `pred_sem_seg.data[0]` с `extra__winner` попиксельно. Зафиксируйте
максимальную абсолютную ошибку оценок, число расхождений меток и ничьих.
При несовместимости ресурсов, порядка, геометрии, оценок или необъяснённых
различиях меток остановитесь. Реальные веса, GPU, это сопоставление и
качество на фасадах не проверялись. Полная матрица Python 3.9/3.12
остаётся для интеграции.

## S1-004 · рамки YOLOE и LPOSS для одного SAM3

У `s1-compare` появился флаг `--refine-yoloe MAX_PER_CLASS` (1–16).
Он добавляет S1.9 (`yoloe_sam3`). С `--refine-lposs MAX_PER_CLASS` получаем
пять результатов на одном RGB, в том числе оба уточнения и отдельный
текстовый SAM3. Без нового флага детектор не запускается. У DINO сохраняются
порог 0,50 и сверка манифеста выбранного набора.

### Что получает модель

- Адаптер рассчитан на [THU-MIG/yoloe, 40cd606cabdbe2b566d6f14a6b162c89206e9a1b](https://github.com/THU-MIG/yoloe/tree/40cd606cabdbe2b566d6f14a6b162c89206e9a1b).
  Проверены по коду [YOLOE](https://github.com/THU-MIG/yoloe/blob/40cd606cabdbe2b566d6f14a6b162c89206e9a1b/ultralytics/models/yolo/model.py)
  и [загрузка текста](https://github.com/THU-MIG/yoloe/blob/40cd606cabdbe2b566d6f14a6b162c89206e9a1b/ultralytics/nn/text_model.py).
  В отдельном процессе вызываются `ultralytics.YOLOE(checkpoint).to(device)`,
  `model.set_classes(texts, model.get_text_pe(texts))` и `model.predict`
  с исходным PIL RGB. Нужна сегментационная модель с `text_model=mobileclip:blt`.
  Ревизия открывает `mobileclip_blt.pt` по относительному пути, поэтому
  на время кодирования текста процесс переходит в каталог проверенного файла.
- `texts` содержит все уникальные подсказки из `vocabularies.domain` в порядке
  классов и фраз. Повторы запрещены. Индекс фразы через канал и имя связан
  с ID онтологии. Класс вне словаря остаётся `unsupported_class`.
  Ни аннотации, ни выходы других методов не участвуют в выборе рамок.
- Сохраняются все строки `boxes.data` после NMS при `conf=0.0`, `iou=0.7`,
  `max_det=300`. На входе сети квадрат 640×640 с сохранением пропорций
  и полями. При `retina_masks=False` исходные маски детектора остаются
  на этой сетке. [SegmentationPredictor](https://github.com/THU-MIG/yoloe/blob/40cd606cabdbe2b566d6f14a6b162c89206e9a1b/ultralytics/models/yolo/segment/predict.py)
  уже вернул XYXY на сетку RGB через `scale_boxes`. Повторного пересчёта нет.
  Проверяем RGB, размеры, классы и конечные координаты в границах кадра.
  Для полуоткрытых рамок округляем начало вниз, конец вверх.
- Сначала применяем `score >= detectors.yoloe.confidence`, затем лимит
  по классу. При равных оценках выше стоит меньшая исходная четвёрка XYXY
  в лексикографическом порядке, далее меньшие индекс фразы и номер строки.
  Причины отсева сохраняются. Процесс YOLOE завершается до загрузки
  сегментаторов. Оба источника используют тот же процесс SAM3, сброс
  подсказок, положительную геометрию без текста, пороги и объединение S1-003.
  Ключ уточнения учитывает источник, артефакт, словарь, RGB и рамки.

### Воспроизведение на CPU

Из корня в готовой среде выполните команды ниже. Для повтора укажите новое
имя каталога. В примере стоят подстановки моделей и настоящие процессы
детектора и SAM3. Код подстановок и его хеш указаны в тесте и конфигурации.

```bash
python -s -B -m unittest tests.test_semantic_adapters tests.test_semantic_remote tests.test_semantic_routes tests.test_semantic_report -v
python -s -B - <<'PY'
from tests.test_semantic_adapters import FrameComparisonTests
FrameComparisonTests().yoloe_example('runs/2026-12-17-s1-004-example-001')
PY
```

В каталоге примера остаются процедурные входы и конфигурация. В `compare/`
ожидаются `run.json` со статусом `completed` и пятью записями,
`resolved_config.json`, `preflight.json`, `events.jsonl`, `units/`, `cache/`
и следующие результаты.

- `yoloe_detections.json` хранит исходные строки, соответствие фраз и ID,
  преобразование, порог, отбор, стоимость и ссылку на кеш. Запись
  `cache/records/<yoloe_cache_key>.json` связывает реализацию, ресурсы
  и SHA-256 входа с NPZ. В нём `detections` содержит XYXY, уверенность и
  индекс фразы, `all_detection_union` объединяет все рамки по классу,
  `box_union` — только переданные в SAM3. Если модель вернула маски,
  они лежат отдельно в `detector_masks`.
- `proposals.json` относится к LPOSS, `yoloe_proposals.json` к YOLOE.
  В `coverage.csv` для YOLOE отдельно указаны инициализация, инференс
  и запрос детектора. `proposal_seconds` включает весь этап подготовки
  рамок, `elapsed_seconds` относится к уточнению. Вложенные времена
  не складывайте.
- В `metrics.json` поле `box_union_localization_controls` оценивает
  объединения отобранных рамок каждого источника как контроль локализации.
  `yoloe_paired_differences` сравнивает уточнение YOLOE с другими методами
  на общих классах. Знаменатель включает все известные валидные пиксели.
  В `classes` и `per_unit.csv` смотрите число и долю положительных пикселей
  внутри рамок (`gt_positive_pixels_reached`, `pixel_reach`), FN снаружи
  и внутри, TP/FP/FN, F1 и IoU. Неопределённые отношения в JSON равны
  `null`. Охват пикселей не измеряет полноту обнаружения объектов.

На кадре 4×7 размер после масштабирования равен 366×640, поля сверху
и снизу по 137 пикселей. Из пяти строк одну отсекает порог 0,5, ещё одну
лимит 2. Остаются `[6,3,7,4)`, `[2,1,5,3)`, `[1,0,6,3)`.
Для DEFECT (ID 42) на 22 известных пикселях рамки достигают 1 из 2
положительных. Контроль даёт TP/FP/FN = 1/5/1, после SAM3 получаем
1/1/1, F1 = 1/2, IoU = 1/3. Замена только аннотаций в тесте меняет
оценку при неизменных рамках и хешах пяти прогнозов.

Отдельная ручная проверка 4×4 учитывает все 16 пикселей. Из положительных
(0,0), (1,1), (3,3) рамка `[0,0,2,2)` охватывает два. Маска (0,0), (1,0)
даёт 1/1/2, F1 = 0,4, IoU = 0,25. Пропущены (1,1) внутри и (3,3) снаружи.
При корректном пустом ответе все положительные остаются пропусками.

### Дома после разрешения · ещё не выполнено

Добавьте к локальному JSON для S1-002 и S1-003 раздел верхнего уровня.
Значения порога и путей иллюстративны. Заранее зафиксируйте словарь,
порог, веса и лимиты. Вне Git храните и конфигурацию, и результаты.

```json
{
  "detectors": {
    "yoloe": {
      "worker_python": "/path/to/yoloe-env/bin/python",
      "source_root": "/path/to/THU-MIG/yoloe",
      "checkpoint": "/path/to/yoloe-v8l-seg.pt",
      "text_checkpoint": "/path/to/mobileclip_blt.pt",
      "device": "cuda:0",
      "confidence": 0.5
    }
  }
}
```

```bash
python -s -B -m scripts.real_eval.semantic_routes s1-check --preflight --config /path/to/semantic-config.json --out runs/2026-12-17-s1-004-check-001
nvidia-smi
```

Остановитесь при несовпадении доверенных SHA-256, ревизии, словаря,
порядка фраз, манифеста или при отсутствии свободной памяти. Проверьте
`detectors.yoloe` в `preflight.json`, включая `resources_checked`, чистые
исходники, конфигурацию MobileCLIP-B, оба checkpoint, токенизатор OpenCLIP
и локальный BPE. В интерпретаторе детектора нужны совместимые torch,
torchvision, clip, timm и open_clip. Убедитесь, что ресурсы DINO, LPOSS
и SAM3 прошли проверки ниже, включая BPE и геометрический API SAM3.
Не останавливайте чужие процессы. Опись не подтверждает работу моделей.

Только затем подставьте один разрешённый TRAIN или VAL кадр вместо примера.

```bash
python -s -B -m scripts.real_eval.semantic_routes s1-compare --config /path/to/semantic-config.json --dataset /path/to/semantic_crop_index/dataset.json --split val --image-id 123 --refine-lposs 2 --refine-yoloe 2 --out runs/2026-12-17-s1-004-frame-001
```

Перед отправкой рамок в SAM3 сравнение повторно проверяет запись YOLOE
по исходной спецификации, ключу и SHA-256 архива, а также привязку рамок
к RGB и словарю. Если архив пропал, повреждён или подменён, запрос
пропускается. Только `yoloe_sam3` получает `failed`, причина остаётся
в `yoloe_proposals.json` и `run.json`. С обоими флагами и четырьмя
исправными маршрутами ожидайте четыре результата, `incomplete` и код 1.
Для повтора после устранения причины выберите новый `--out`.

При нехватке ресурса YOLOE другие маршруты сохраняются, сравнение
неполное (код 2). Неизвестный класс в ответе, устаревший RGB, неверная
геометрия или повреждённые данные дают ошибку (код 1). До выяснения причины
не интерпретируйте частичное сравнение. Реальные веса, GPU, локальная
проверка одного кадра и полная матрица Python 3.9/3.12 здесь не проверялись.

## S1-003 · уточнение компонент LPOSS с помощью SAM3

Из корня репозитория добавьте к `s1-compare` флаг `--refine-lposs MAX_PER_CLASS`
для четвёртого результата S1.11 (`lposs_sam3`). Без флага сохраняется S1-002.
Входом служит один исходный RGB из TRAIN или VAL. На этом кадре проверяем
исполнение и ошибки отдельных стадий. Делать вывод о преимуществе метода
по одному кадру нельзя.

### Правило до оценки

1. Используется сохранённый в этом запуске результат S1.5 (`lposs_stock`).
   Проверяются RGB, словарь и SHA-256 артефакта. Для каждого канала выделяем
   4-связные компоненты `predictions[channel] & covered`, включая одиночные
   пиксели. Идём по порядку `vocabularies.domain`. Внутри класса выбираем
   от 1 до 16 рамок по заданному лимиту, если они есть. Порядок задают
   убывающая площадь компоненты и затем возрастающие `y0, x0, y1, x1`.
   Оставшиеся компоненты учитываются в `discarded.proposal_cap`.
   Выходы DINO и текстового SAM3, разметка и область оценки в отбор не входят.
2. В отдельную операцию `refine_boxes` передаются RGB и проверенные предложения.
   Обычный `predict` принимает только RGB. Рамка целочисленная, полуоткрытая,
   `0 ≤ x0 < x1 ≤ W`, `0 ≤ y0 < y1 ≤ H`. Весь RGB передаётся в тот же
   worker SAM3. Перед каждым запросом вызывается `reset_all_prompts`.
   Для [Sam3Processor на проверенной ревизии](https://github.com/facebookresearch/sam3/blob/7f473cfd983d5eb43040ff608f66bff0d7bdcb53/sam3/model/sam3_image_processor.py)
   вызов `add_geometric_prompt(box=…, label=True, state=…)` получает
   `[(x0+x1)/(2W), (y0+y1)/(2H), (x1-x0)/W, (y1-y0)/H]`. Обратное
   преобразование проверяется на родной сетке. Текст класса не передаётся
   (`text_used=false`). Внутренний маркер процессора для этого режима — `visual`.
   Класс остаётся тем, который предложил LPOSS.
3. Для каждого возвращённого экземпляра внутри рамки берём
   `score = instance_score × masks_logits`. В этой версии процессора
   `masks_logits` уже содержит вероятность. Действуют фильтр экземпляров
   `confidence_threshold` процессора и порог S1.7 для score. Пиксель принимается
   при `score > 0` и `score >= confidence`. У экземпляра должен остаться хотя
   бы один такой пиксель. Внутри класса берём максимум score по экземплярам
   и рамкам, за рамками оставляем нули. Классы могут перекрываться.
   Пустой список от исправного LPOSS даёт нулевой прогноз без вызовов
   геометрических подсказок. Все известные положительные пиксели тогда дают FN.

### Проверено на CPU с подстановками

Команды запускаются в готовом CPU-окружении. Второй вызов отдельно проверяет
сквозной пример. Для нового запуска синтетики выберите свободный `--out`.

```bash
python -s -B -m scripts.real_eval.semantic_routes s1-compare --help
python -s -B -m unittest tests.test_semantic_adapters.FrameComparisonTests.test_lposs_to_sam3_native_boxes_and_counterfactual_labels -v
python -s -B -m unittest tests.test_semantic_adapters tests.test_semantic_routes tests.test_semantic_remote tests.test_semantic_report tests.test_segmentation_metrics -v
python -s -B -m unittest tests.test_semantic_dino.SemanticMetadataTests tests.test_semantic_config tests.test_semantic_geometry tests.test_semantic_cache -v
python -s -B -m scripts.real_eval.semantic_routes s1-check --synthetic --out runs/2026-12-17-s1-003-synthetic-001
```

На кадре 4×7 с лимитом 2 выбраны четыре рамки из пяти компонент, в том
числе `[6,3,7,4)` на неизвестном пикселе. Приняты три маски, отклонены
две подсказки. В область оценки вошли 22 пикселя, включая чёрный пиксель.

| Класс фикстуры | TP/FP/FN S1.11 | F1 | IoU | Покрыто из 22 | FN вне / внутри рамок |
|---|---|---|---|---|---|
| 17 ELEMENT | 15/0/7 | 30/37 | 15/22 | 16 | 6 / 1 |
| 42 DEFECT | 1/1/1 | 1/2 | 1/3 | 6 | 1 / 0 |

При замене только аннотаций остались те же подсказки и SHA-256 всех четырёх
прогнозов. Известных пикселей стало 26, FN для DEFECT стал равен нулю.
Подстановки LPOSS и процессора SAM3 прошли через реальные процессы worker.
Последняя команда отдельно проверяет прежнюю синтетику S1-001.

### Дома после отдельного разрешения

Используйте локальные исходники, веса, BPE, интерпретаторы и тот же фиксированный
словарь, что для S1-002 ниже. Сначала проверьте ресурсы и свободную память.
Укажите `"confidence": 0.5` у DINO и опустите `current_manifest` либо сверьте
его с выбранным набором по SHA-256.

```bash
python -s -B -m scripts.real_eval.semantic_routes s1-check --preflight --config /path/to/semantic-config.json --out runs/2026-12-17-s1-003-check-001
nvidia-smi
```

Сверьте опись по инструкции S1-002. SHA-256 проверенного файла
`sam3/model/sam3_image_processor.py` равен
`d8738a0efb6138b01c0dc5deceffd29de9e675860a9a1ed3822b08766373333b`.
Если локальная версия отличается, проверьте её формат рамок, сброс состояния
и смысл `masks_logits` до вызова. Опись и подстановка не подтверждают
совместимость локального процессора. Следующая команда ожидает проверки
дома. Замените пример `val`, `123` на один разрешённый TRAIN или VAL кадр.

```bash
python -s -B -m scripts.real_eval.semantic_routes s1-compare --config /path/to/semantic-config.json --dataset /path/to/semantic_crop_index/dataset.json --split val --image-id 123 --refine-lposs 2 --out runs/2026-12-17-s1-003-frame-001
```

### Проверка результата S1.11

- В дополнение к файлам S1-002 ниже проверьте `proposals.json`. В нём указаны
  `lposs_cache_key`, `lposs_sha256`, хеш RGB, лимит, число компонент и ответы
  по классам. У каждого обработанного запроса есть рамка, ID класса, координаты
  для процессора, число экземпляров и принятых масок. Причины отклонения
  `no_instances` и `no_positive_mask_in_box` различаются.
- В NPZ уточнения `class_covered[C,H,W]` содержит объединение запрошенных
  рамок по классу, `covered[H,W]` объединяет классы. Массив
  `extra__prompt_counts` хранит пары «получено, принято». Срез
  `extra__accepted_masks[start:end]` по `mask_bytes` содержит по
  `ceil(площадь рамки / 8)` байтов на маску. Распакуйте каждую через
  `np.unpackbits` с `count`, равным площади рамки, и восстановите форму
  `(y1-y0, x1-x0)`. Объединение проверяется по `predictions`.
- В `metrics.json` поле `paired_differences` даёт S1.11 минус каждый
  самостоятельный метод на общих для этой пары классах. Покрытие равно доле
  известных валидных пикселей внутри области прогноза. Знаменатель оценки
  одинаков для всех методов. `fn_outside_boxes` указывает на пропуск при отборе
  рамок, `fn_inside_boxes` — на пропуск после запроса. `unsupported_class`
  отделён от `grid.unknown_label_pixels`. Неопределённые метрики остаются `null`.
- В `coverage.csv` у S1.11 отдельно записаны `lposs_elapsed_seconds`,
  `proposal_seconds` и `elapsed_seconds` уточнения. При повторном использовании
  процесса инициализация SAM3 общая. Для полного запуска нужны четыре записи,
  общие оцениваемые классы и код 0. При недоступности DINO уточнение возможно,
  сравнение останется `incomplete`. Отсутствие LPOSS, SAM3 или метода
  геометрических подсказок блокирует S1.11 с причиной и кодом 2. Некорректный
  ответ или ошибка исполнения дают код 1. Успешные результаты сохраняются.

## S1-002 · три отдельных сегментатора на одном снимке

`s1-compare` запускает модели на **одном согласованном TRAIN или VAL снимке**.
Это проверка тракта, по которой нельзя ранжировать модели для диссертации.
Команды выполняются из корня репозитория. Все локальные входы, конфигурации,
веса и результаты храните вне Git. У каждой попытки новый `--out`.

### Проверено на CPU с синтетическими входами

```bash
python -s -B -m unittest tests.test_semantic_adapters -v
python -s -B -m unittest tests.test_semantic_adapters.FrameComparisonTests.test_native_comparison_and_counterfactual_labels -v
python -s -B -m scripts.real_eval.semantic_routes s1-check --synthetic --out runs/2026-12-16-s1-002-synthetic-001
```

Второй вызов отдельно повторяет сквозной пример из первого. Тест создаёт
временный `semantic_crop_index`, запускает CLI и проверяет файлы в рабочих
интерпретаторах. Подставлен только `SemanticPool.predict`, поддельные байты
весов не загружаются. Для сетки 4×7 и двух кропов 4×4 с шагом 3 проверено
22 известных пикселя из 28. Из оценки исключены четыре неизвестных, один
прозрачный и один независимо помеченный невалидным. Чёрный пиксель с дефектом
остался в оценке. У подстановки DINO для элемента 22 TP. Для дефекта на шве
один TP, рядом один FP, ещё один дефект пропущен. Получены F1 = 0,5 и IoU = 1/3.
При удалении пропущенного дефекта из GT изменились FN и хеш входа оценки.
Промпты и контрольные суммы прогнозов всех трёх подстановок совпали.
В отдельном тесте TRAIN без дополнительной маски остались 23 известных
пикселя. Через настоящий процесс worker и протокол NPZ прошла подстановка
пустых ответов SAM3. При двух отсутствующих методах сохранились один
результат и статус `incomplete`. Последняя команда отдельно проверяет
прежнюю синтетику S1-001.

### Дома, до разрешения на инференс

Подготовьте локальный JSON semantic routes. Можно оставить только три записи
`segmenters` из сгенерированного конфига и словарь `vocabularies.domain`.
Сохраните параметры и абсолютные пути к соответствующим `worker_python`,
исходникам и весам. Для двух текстовых моделей выберите `variants=["domain"]`.
Нужен один заранее утверждённый список `name`, `prompts` и при наличии `group`.
Его состав и порядок не зависят от разметки выбранного кадра.

| План и ключ в segmenters | Обязательные ресурсы и сверка SHA-256 | Решение на исходной сетке |
|---|---|---|
| S1.0 · `dino_semantic` | `kind=dino_semantic`, `variants=["fixed"]`. Именно `training_run` из объявления замороженной головы. По `run.json` сверяются `config.json`, `summary.json`, `best.pth`, backbone из `config.checkpoint`, дерево Python DINOv2, обработка и ID каналов. | ViT-S/14, четыре последние карты, BN и свёртка 1×1. Независимый sigmoid с фиксированным порогом 0,50. Край кропа дополняется, за каждую точку отвечает один кроп по середине перекрытия. |
| S1.5 · `lposs_stock` | `kind=stock_lposs`, локальные `source_root`, `model_config`, `clip_checkpoint`, `dino_source_root` с `hubconf.py`, `dino_checkpoint`. Проверьте оба веса, YAML и оба дерева исходников. | Весь RGB. Некалиброванный softmax по словарю с записанным `softmax_scale`. Только победитель при score ≥ порогу. |
| S1.7 · `sam3` | `kind=sam3`, локальные `checkpoint`, пакет SAM3 и словарь токенизатора `bpe_path`. Сверьте веса, BPE и код пакета. Для отдельного checkout задайте `source_root` и явный путь BPE. | Весь RGB, независимые текстовые запросы. Максимум произведения уверенности экземпляра и вероятности маски. Score должен быть положительным и ≥ порогу. Без детекций маска поддерживаемого класса пуста. |

В `segmenters.dino_semantic` явно задайте `"confidence": 0.5`. Тогда
`s1-check --preflight` и `s1-compare` покажут 0,50. Без этого поля общая
опись S1-001 показывает `semantic.confidence` (по умолчанию 0,25), а
`s1-compare` применяет 0,50 из рецепта головы. Любое другое явное значение
у DINO блокирует S1.0 до предсказания. Пороги текстовых методов сохраняются.

Поле `segmenters.dino_semantic.current_manifest` можно опустить. Для аудита
TRAIN из checkpoint команда `s1-compare` передаёт worker путь к манифесту
выбранного `--dataset`. Явный путь допустим при совпадении SHA-256, включая
побайтовую копию. Расхождение блокирует только DINO. При успешных LPOSS и
SAM3 останутся две записи, код 2, `incomplete` и `comparison_complete=false`.

Укажите `crop_size` и `crop_stride` головы по индексу обучения.
При наличии `dataset.json` обучения команда восстанавливает геометрию по
привязанному SHA-256, включая поле `stride`. Расхождение блокирует S1.0.
При недоступном индексе нужны оба явных значения. Статус обучения
`completed_smoke` или `completed_exploratory` остаётся в описи.
Для текста порог берётся из `segmenters.<ключ>.confidence`, затем
из `semantic.confidence`, по умолчанию 0,25. У SAM3 отдельно действуют
`confidence_threshold` процессора и `mask_threshold` масок экземпляров.

Следующие команды **ожидают локальных ресурсов дома**. Замените пути на
свои. Первая команда проверяет метаданные и байты без загрузки модели.

```bash
python -s -B -m scripts.real_eval.semantic_routes s1-check --preflight --config /path/to/semantic-config.json --out runs/2026-12-16-s1-002-check-001
nvidia-smi
```

Проверьте `run.json` и `preflight.json`. Для каждой выбранной записи нужны
`resources_checked` и совпадение `preflight.files.*.sha256`,
`preflight.sources.*.sha256`, для DINO также `origin.ontology_sha256`,
для LPOSS и SAM3 одинаковый `vocabularies.domain.sha256`. Это хеш упорядоченных
нормализованных записей словаря, включая тексты. Сверьте их с доверенной
локальной описью и хешем входного JSON. Конкретные пути и значения для
частных весов в репозитории не заданы. При неизвестном происхождении,
расхождении хешей, недоступном GPU или недостатке памяти остановитесь.
Проверьте процессы и свободную память на выбранном устройстве непосредственно
перед вызовом. Чужие процессы не останавливайте. Завершившийся preflight
не доказывает совместимость checkpoint и окружения worker.

### Дома, только после отдельного разрешения на выбранный кадр и модели

Следующий вызов **ожидает проверки дома**. Подставьте утверждённые split
и ID вместо примера `val` и `123`. Нужен `dataset.json` подготовленного
`semantic_crop_index` со связанными COCO, manifest, split, crops и исходной
фотографией. Поле `prepared` парного маршрута здесь не используется.

```bash
python -s -B -m scripts.real_eval.semantic_routes s1-compare --config /path/to/semantic-config.json --dataset /path/to/semantic_crop_index/dataset.json --split val --image-id 123 --out runs/2026-12-16-s1-002-frame-001
```

При наличии отдельной маски добавьте `--valid-mask /path/to/valid.npy`
с булевой матрицей H×W того же кадра. До чтения RGB проверяются split и ID.
TEST запрещён. Все методы получают исходный uint8 RGB без поворота EXIF,
warp, GT или указаний на целевые области. Для головы текстовый список пуст.
Каждая конфигурация проверяется в её worker, затем модели загружаются
по одной и освобождаются после ответа или ошибки. Парный `semantic_dino`
не запускается. Недоступный метод можно пропустить при явно разрешённой
частичной проверке, сохранив его причину в отчёте. Подстановок в CLI нет.

#### Ожидаемые артефакты и правила чтения

- `run.json`, `resolved_config.json`, `events.jsonl`, `preflight.json`
  связывают ID попытки, исходники, конфигурацию, вход, онтологию и ресурсы.
  По `input_cache_key` откройте `cache/records/<ключ>.json` и его
  `artifact_path` относительно `cache/`. В NPZ лежат исходный RGB, packed,
  opaque, support и единая маска `valid = opaque & (packed != 0)` с учётом
  дополнительной валидности. Нулевые биты означают неизвестную разметку.
- В `units/<unit_id>.json` указаны `cache_key` и `cache_artifact`.
  В NPZ метода остаются его собственные `scores[C,H,W]`, булевы `predictions`,
  `covered[H,W]` и массивы `extra__*`, включая исходные экземпляры SAM3.
  Список `head` связывает канал с ID, точным именем и битом prepared.
  Порядок выхода сверяется с головой или фиксированным словарём.
- Для DINO сверьте `dataset_provenance.paths.manifest` и
  `dataset_provenance.sha256.manifest` в `run.json` с
  `segmenters.dino_semantic.preflight.files.current_manifest` в `preflight.json`.
  Аудит worker лежит в `cache/records/<cache_key>.json` по пути
  `metadata.method_metadata.checkpoint_origin_audit`. Проверьте `current_manifest`,
  `train_overlap_by_current_split` и `warnings`. Совпадение TRAIN с VAL допускает
  диагностику, но исключает вывод о независимости. При неизвестном происхождении
  TRAIN независимость также не подтверждена. Совпадение внутри TRAIN допустимо.
- `metrics.json` и `per_unit.csv` содержат поклассовые TP, FP, FN, F1 и IoU.
  Сравнивайте строки `comparable=true` на пересечении `common_class_ids`
  успешно выполненных методов. У `unsupported_class` метрики пусты.
  Перекрытия считаются по одному разу в каждом классе. Непокрытый пиксель
  остаётся отрицательным при любом пороге и может дать FN.
- `coverage.csv` различает все непокрытые пиксели и `uncovered_known_pixels`,
  показывает статусы, причины и время в секундах. `elapsed_seconds` относится
  к инференсу, `init_seconds` к инициализации, `wall_seconds` включает также
  запуск, обмен с worker, освобождение, экспорт и оценку метода. Пиковая память
  в байтах остаётся пустой, если worker её не измерял. Покрытие не изменяет
  область оценки.

Код 0 и `completed` ожидаются при трёх ответах с общими оцениваемыми классами.
При `incomplete` сохраните успешные записи и проверьте причины. Код 2 означает
блокировку или отсутствие общих оцениваемых классов, код 1 — ошибку исполнения
или нарушение контракта, 130 — прерывание. Занятый `--out` отклоняется с кодом 2
без записи. Для повтора выберите новый каталог.

## S1-001 v2 · проверка одного кадра на CPU, 2026-12-16

`s1-check` имеет два взаимоисключающих режима. Оба требуют нового каталога.
Они обходят очередь пар, загрузку prepared, smoke и GPU. Если в описи
настроен YOLOE, его файлы проверяются в интерпретаторе детектора.
Нужна готовая CPU-среда проекта. Проверка не выбирает модель или порог
и не открывает TEST.

### Синтетика и повтор

Из корня текущего checkout выполните

```bash
python -s -B -m unittest tests.test_semantic_adapters tests.test_segmentation_metrics -v
python -s -B -m scripts.real_eval.semantic_routes --help
python -s -B -m scripts.real_eval.semantic_routes s1-check --synthetic --out runs/2026-12-16-s1-v2-001
python -s -B -m scripts.real_eval.semantic_routes s1-check --synthetic --out runs/2026-12-16-s1-v2-002
```

Фикстура D состоит из двух процедурных RGB uint8 8×12×3 в порядке ранний → поздний.
Преобразование единичное. У одного искусственного здания и ракурса две даты,
время доступности неизвестно, режим ретроспективный. Из 96 пикселей остаются
88 с геометрической опорой, 84 совместно видимых, 83 с известной разметкой.
Для S1 используется только поздний RGB. Вход подстановки ограничен копией RGB
и объявленной подсказкой. Сетка исходная, массивы индексируются `[y,x]`,
рамки `[x0,y0,x1,y1)` полуоткрытые.

Тестовая выгрузка задаёт 17 → ELEMENT → state/0 и 42 → DEFECT → state/1.
Эти ID действуют только в фикстуре. Для packed uint16 допустимы 1–16 каналов.
Нулевой набор битов неизвестен. Область оценки одного кадра равна
`geometry & visible & (packed != 0)`. Покрытие `covered` хранится отдельно.
Вне покрытия предсказания отрицательны даже при пороге 0, а пропущенные
положительные пиксели учитываются как FN. Внутри действует `score >= confidence`.
Пересекающиеся кропы объединяются через `stitch` до подсчёта пикселей.
Без известных меток F1 и IoU равны `null`. Вне словаря фиксированной головы
класс получает `unsupported_class`. Порядок выхода сверяется с описанием головы.

Ожидаются четыре записи двух подстановок, seed 0. Прямая подстановка даёт
независимые scores 0,9 для элемента и 0,8 для дефекта в `[1,2]` и
`[2:4,6:8]`, в остальных точках второго канала 0. Порог 0,5 проверяет
только арифметику. Вторая подстановка уточняет предсказанные области.
Для LPOSS имитируется конкуренция текстов `surface detail` и `other`
с некалиброванным softmax масштаба 10 и выделением 4-связных компонент.
Для OVD рамки возвращаются из сетки 16×24 в 8×12, края округляются наружу.
Текст `absent` имитирует пустой ответ детектора. Обе ветки используют
подставное уточнение. Геометрические запросы к локальному SAM3 вынесены в S1-003.

| Подстановка и подсказка | Покрытие | ELEMENT TP/FP/FN | DEFECT TP/FP/FN | DEFECT F1 / IoU |
|---|---:|---|---|---|
| Прямая, фиксированная голова | 96 | 83/0/0 | 3/0/0 | 1 / 1 |
| Компонента LPOSS | 6 | 3/0/80 | 1/1/2 | 0,4 / 0,25 |
| Рамка OVD | 13 | 3/0/80 | 1/1/2 | 0,4 / 0,25 |
| OVD без предложений | 0 | 0/0/83 | 0/0/3 | 0 / 0 |

В `run.json` проверьте `status=completed`, `config_revision`, хеши кода,
`dataset_provenance` и `artifact_sha256`. Манифест прогнозов — список `units`
и `units/<ключ>.json`. По `input_cache_key` и ключам прогнозов читайте
`cache/records/<ключ>.json` и указанные там NPZ относительно `cache/`.
Входная запись содержит обе даты, исходные биты, опору и видимость.
У прогноза есть float32 `scores[C,H,W]` в [0,1], булевы `predictions`,
`support`, `valid`, `covered` и массивы `extra__*` для предложений.
Признаки у этих подстановок отсутствуют. Для доступных признаков фиксируются
форма и привязка. `elapsed_seconds` измеряет время в секундах, в записи
прогноза учитывается преобразование с проверкой, в run — вся проверка до
финализации. Неизмеренные величины остаются неизвестными.

Сравнивайте между попытками `arrays.*.sha256` (тип, форма и значения),
поклассовые строки `per_unit.csv` и метрики `metrics.json`, исключая ID и время.
Тест `test_repeated_synthetic_numerical_parity_and_artifact_chain` перечитывает
кэш и сравнивает массивы и поклассовые результаты. При любом расхождении
входов, онтологии, опоры или контрольных сумм остановитесь. Сохранённые
запуски оставьте без изменений.

### Локальные ресурсы дома

Передайте существующий JSON semantic routes или создайте его минимальную
копию вне Git. Пример с заведомо отсутствующими ресурсами воспроизводит
диагностику. Для проверки дома укажите абсолютный путь к завершённому
`training_run` вместо `null` и путь к локальному файлу SAM3. Размер и шаг
кропа должны соответствовать проверяемой конфигурации.

```json
{
  "schema_version": 1,
  "segmenters": {
    "dino_semantic": {
      "kind": "dino_semantic", "training_run": null, "variants": ["fixed"],
      "confidence": 0.5, "crop_size": 512, "crop_stride": 448
    },
    "sam3": {
      "kind": "sam3", "checkpoint": "/missing/s1/sam3.pt", "variants": ["domain"]
    }
  },
  "vocabularies": {"domain": [{"name": "CRACK", "prompts": ["crack in a wall"]}]}
}
```

Укажите точный путь к JSON. Если есть ранее зафиксированный SHA-256,
сверьте его до запуска. Используйте новый номер для каждой попытки.

```bash
set -eu
cfg=/path/to/semantic-config.json
if [ -n "${EXPECTED_CONFIG_SHA256:-}" ]
then
  printf '%s  %s\n' "$EXPECTED_CONFIG_SHA256" "$cfg" | sha256sum --check -
fi
python -s -B -m scripts.real_eval.semantic_routes s1-check --preflight --config "$cfg" --out runs/2026-12-16-s1-v2-preflight-001
```

Оба режима пишут `resolved_config.json`, `run.json`, `events.jsonl`,
`coverage_matrix.csv` и `preflight.json`. Последние два файла показывают
метод, подсказку, ограничения и причину по каждой строке S1.0–S1.13.
`registered` означает наличие адаптера с неполной проверкой,
`resources_checked` — сверку локальных файлов и параметров,
`unavailable` — ошибку запрошенной конфигурации, `not_implemented` — отсутствие
реализации. Статус `opt_in` у S1.11 отсылает к флагу `--refine-lposs`.
Код 0 означает завершение запрошенной проверки. Код 2 и
`blocked` ожидаются для приведённого JSON. Проверьте обе причины в `blocked`.
Код 2 также возвращается при занятом каталоге без записи в него.
Код 1 означает ошибку проверки. При несовпадении хешей исходников, весов,
конфигурации или словаря с доверенной описью остановите сравнение.
Веса не загружаются в модель, совместимость и научный результат неизвестны.
В preflight нет прогнозов или метрик. У SAM3 `package_check` оставляет
проверку пакета в рабочем окружении открытой даже при `preflight.ok=true`.
Для `stock_lposs` дополнительно проверяется наличие файла
`<dino_source_root>/hubconf.py` без исполнения. Для `stock_maskclip` DINO не нужен.

Для S1.0 и S1.1 один адаптер DINO. Парный `change_methods.semantic_dino`
в опись не входит. Проверяются связь `best.pth`, `config.json`, `summary.json`
с `run.json`, замороженный ViT-S/14, линейная голова, каналы и обработка.
`same_as_s1_1=true` относится к той же голове при тех же явно заданных
кропах и штатной обработке по метаданным. Без доказательств совпадение
остаётся `null`. Фиксированный legacy MaskCLIP сохраняет исходный словарь.
Если указан его `training_run`, проверяются рецепт и хеш checkpoint внутри
этого запуска. Даже такая связь сама по себе не подтверждает адаптацию LPOSS.

Zero-shot использует текст без размеченных опор. Отдельная проверка
`support_plan` работает с упорядоченным синтетическим пулом TRAIN,
зафиксированным по SHA-256. Копии, кропы и одобренные алиасы имеют одну
проверенную физическую группу. Из опор исключаются все здания запроса, даже
для TRAIN. При четырёх доступных зданиях запросы 1 и 5 дают 1 и 4 опоры,
второй отмечен `insufficient`. Вложенные 25/50/100% обучающих зданий
берутся из исходного пула независимо от запроса. Обучение и настройка на предсказании
отключены. Рамки из GT запрещены. Для будущего сравнения подбор порогов
допустим на VAL. Научные выводы по диагностической фикстуре не делаются.

## Парные маршруты

Этот запуск использует готовые веса и тот же `real_temporal_prepared`, что широкий
прогон. Обучение, скачивание весов и новая подготовка данных не запускаются.
Модели выполняются последовательно; результаты сохраняются после каждой единицы
работы. Отсутствующий checkpoint или окружение блокирует конкретную модель,
остальные продолжают работу. Такой запуск не считается полностью успешным.

## Данные и сравнения

Начальная проверенная выборка содержит 12 фасадов, 74 кадра и 62 пары PREVIOUS;
в VAL — 5 фасадов,
26 кадров и 21 пара PREVIOUS. Размер подготовленных кропов — 512×512. Эти числа
описывают выбранный prepared, а не ограничение программы: фактический состав
берётся из его `manifest.json`. Старый майский `tiles_manifest.csv` не нужен.
Снимки, геометрическая поддержка и соответствие каналов сохраняются из prepared.
GT используется только при оценке; по GT не выбираются области для inference.

По умолчанию используются PREVIOUS и отдельные VAL, TEST, TRAIN. Выборка заранее
обогащена изменениями; это диагностика выбранных фасадов, а не репрезентативная
оценка полного TEST. Принадлежность кадра текущему VAL/TEST сама по себе не
доказывает, что старый дообученный MaskCLIP его не видел. Неустановленное
пересечение с обучением остаётся неизвестным. TRAIN не смешивается с VAL/TEST;
метрики усредняются сначала внутри фасада, затем между физическими фасадами.

| Сравнение | Что измеряем |
|---|---|
| Сегментация каждого снимка | Классовые P/R/F1/IoU на известных размеченных пикселях |
| Исходный CD | Локализация изменения состава аннотаций между двумя датами |
| CD → семантическое описание (`change_first`) | Повторная сегментация RGB-кропов обеих дат в областях CD; исходная бинарная CD-маска сохраняется |
| Семантика → ограничение готовой CD-карты (`semantic_first_gate`) | Изменение Precision/Recall/FPR после отбора областей |
| Семантика → повторный CD на RGB-кропах (`semantic_first_rerun`) | Поведение того же детектора при уменьшенном пространственном контексте |

Фильтрация готовой карты не экономит уже затраченное время CD. Повторный запуск
на кропах — отдельный эксперимент: контекст, стоимость и предсказание могут
измениться. Кропы берутся из исходного RGB, вокруг кандидатов добавляются поля;
маска не рисуется поверх RGB. Оценка остаётся на полной известной поддержке пары:
пропущенные ROI изменения учитываются как FN. Уменьшать область оценки до
предсказанных ROI нельзя.

Бинарный CD не получает способность распознавать тип повреждения только от
классовой таблицы. Временной GT здесь — изменение состава аннотаций, не отдельная
экспертная разметка физического события. Качество сегментации, локализации CD и
семантического описания нужно показывать раздельно.

В `change_first` отдельно сохраняются дешёвая абляция с обрезкой готовой
семантики (`change_first_cached_clip`) и реальная сегментация ROI
(`change_first_roi`). Интерпретация содержит число пикселей каждого понятия
до/после и gain/loss внутри исходной CD-маски. Основной `change_first` сохраняет
также изменения без распознанного типа. Его нельзя объявлять улучшением бинарного
CD, если маска сохранена без изменений. Отдельная абляция
`change_first_refined` пересекает исходную CD-маску с предметными предсказаниями
ROI. Это может повысить точность и потерять изменения неизвестного типа;
потеря Recall оценивается на той же полной поддержке.

## Готовые модели и словарь

| ID в конфигурации | Режим | Источник |
|---|---|---|
| `dino_semantic` | Фиксированная голова | `training_run` из сохранённой конфигурации/происхождения исходного прогона |
| `maskclip_head` | Фиксированные legacy-классы | Head-only, epoch 4, критерий no-background mIoU |
| `maskclip_depth1` | Фиксированные legacy-классы | Depth 1, epoch 3, критерий damage macro mIoU |
| `maskclip_stock` | Открытый словарь | Локальная stock MaskCLIP-ветвь |
| `lposs_stock` | Открытый словарь | Локальная genuine LPOSS-ветвь |
| `sam3` | Текстовые запросы и маски экземпляров | Локальный `models/sam3.pt`, отдельное существующее окружение |

Конфигурация сохраняет точные найденные ранее имена двух MaskCLIP checkpoint.
Для depth 1 выбран epoch 3 по damage macro IoU, а не epoch 5 по немного большему
общему mIoU. Старый backup epoch 284 не добавляется: протокол и происхождение
несопоставимы с этим выбором. Эти критерии выбора не являются результатами на
нынешних temporal-кропах.

У старого MaskCLIP 11 каналов с `BACKGROUND`, без `ADVERTISEMENTS`. У текущей
разметки 11 предметных классов, включая `ADVERTISEMENTS`, без `BACKGROUND`.
Классы сопоставляются по имени, а не по номеру или числу каналов. Недоступный
класс остаётся N/A. Совпадение имени орнамента также не устраняет различие старой
и новой инструкции разметки. Фиксированные головы не получают новые классы
от передачи более длинного словаря.

Открытые модели запускаются в трёх условиях:

1. `domain`: точные названия классов из prepared и явно сохранённые промпты.
2. `expanded_flat`: те же промпты предметных классов и дополнительные понятия
   в одном словаре. Для MaskCLIP/LPOSS это проверка конкуренции классов.
3. `expanded_layered`: тот же расширенный словарь, но решения формируются
   отдельно для групп `domain`, `structure`, `material`, `context`. Повреждение
   может сосуществовать со стеной или материалом; это не обязательный выбор
   единственного класса среди всех понятий.

Точный исторический `heritage_context60` в доступном коде не найден. Поэтому
новая конфигурация явно задаёт **новый** словарь
`facade_context_v1_2026-10-18`: текущие предметные классы плюс `WALL_SURFACE`,
`WINDOW`, `DOOR`, `BALCONY`, `DRAINPIPE`, `AIR_CONDITIONER`, `BRICKWORK`,
`STONEWORK`, `TREE`, `VEHICLE`, `SCAFFOLDING`. Он не воспроизводит старый
эксперимент с 60 понятиями. Конкретные английские промпты записаны в JSON
конфигурации и входят в происхождение результатов.

Для точного найденного пользователем словаря есть `--expanded-vocabulary`.
Поддерживается JSON или YAML со списком `concepts`/`classes`, например:

```json
{
  "name": "my_exact_vocabulary",
  "concepts": [
    {"name": "CRACK", "prompts": ["crack in a wall"], "group": "domain"},
    {"name": "WINDOW", "prompts": ["window"], "group": "structure"}
  ]
}
```

Предметные категории prepared всегда остаются в обоих условиях. Если файл
задаёт для них новые промпты, одинаковые промпты используются и в `domain`, и
в расширенных условиях: меняется состав словаря, а не одновременно текст
запроса. Для дополнительных понятий без GT сохраняются маски и визуализации;
их качество нельзя объявлять измеренным IoU текущего damage benchmark.

У SAM3 независимые текстовые запросы сохраняются вместе с масками экземпляров.
Объединение экземпляров внутри одного понятия допустимо для семантической
метрики, но исходные экземпляры сохраняются. Стену и окно не нужно необратимо
сливать в единственный слой. Для SAM3 само добавление независимого запроса не
создаёт softmax-конкуренцию, характерную для MaskCLIP/LPOSS. Проверка пересечений
и агрегации масок отделена от качества исходного запроса. Слова `missing element`
не гарантируют, что модель умеет находить отсутствующий объект.

## Настройка и последовательный запуск

Ниже имена prepared и широкого запуска из предыдущего сценария. Если фактический
запуск сохранён под другим именем, меняются только эти пути. Выполнять после
освобождения GPU, из checkout с этим кодом; `python` — существующее рабочее
окружение проекта. `configure` не импортирует GPU-модели.

```bash
cd /home/sasha/Facade_Change_Benchmark

python -m scripts.real_eval.semantic_routes configure \
  --prepared /home/sasha/Facade_Change_Benchmark/runs/2026-10-17-night-prepared-001 \
  --reuse-run /home/sasha/Facade_Change_Benchmark/runs/2026-10-18-night-run-001 \
  --lposs-root /home/sasha/LPOSS \
  --sam3-checkpoint /home/sasha/Facade_Change_Benchmark/models/sam3.pt \
  --sam3-python /home/sasha/miniconda3/envs/sam3_facades_20260907/bin/python \
  --out /home/sasha/Facade_Change_Benchmark/runs/2026-10-18-semantic-config-001.json
```

Если LPOSS работает в другом окружении, передать его точный абсолютный Python
через `--lposs-python`. Если stock-код находится в отдельном checkout, указать
`--stock-root`; путь для дообученных MaskCLIP остаётся `--lposs-root`.
Если основной checkout не содержит stock-конфига и исходников, `configure`
проверяет два известных соседних каталога: `LPOSS_pr58_cuda_20260820` и
`Compress_to_prevent`. Он выбирает только единственный полностью найденный
checkout. При неоднозначности нужен явный `--stock-root`; указанный пользователем
путь не заменяется. Автопоиск использует только существующие локальные пути и кэш весов. Наличие
файла при configure ещё не означает успешную загрузку: runtime-проверка идёт
перед inference. Диагностика находится в `configure_diagnostics`; недостающая
модель остаётся явно указанной в `segmenters`.

Основная команда запускает единую очередь: сначала smoke всех маршрутов и
словарей на двух парах каждого split, затем при успешном smoke автоматически
полный VAL → TEST → TRAIN с той же конфигурацией. В очередь входят все шесть сегментаторов из
таблицы и три исходных CD-метода. Smoke сохраняется в подкаталоге `smoke`
основного результата, а его совместимые предсказания входят в общий кэш.
`--resume` допустим и при первом запуске; ту же команду можно повторить после
прерывания. Ошибка независимой модели фиксируется явно, доступные модели
продолжают работу; итог с ошибками получает статус `completed_with_failures`.
При любых ошибках smoke полный прогон автоматически не запускается: код выхода 1
сохраняет результаты доступных методов для диагностики и продолжения через `--resume`.
Если заблокированы все CD-методы или ни одна базовая CD-пара очередного split
не вычислилась, очередь останавливается до сегментации со статусом `blocked`
и кодом выхода 2. Полный запуск после такого smoke не начинается.
Ctrl+C сохраняет доступный частичный отчёт со статусом `interrupted` и кодом 130.

В терминале автоматически отображаются `tqdm`: общий счётчик этапов SMOKE/FULL
и текущие изображения, пары или задания метода. Внутри пары видны фасад, годы,
CD-метод и `ROI i/N`. Счётчики `cache`, `imported`, `computed` показывают источник
готовых предсказаний; `failed_units` отмечает ошибки. Счётчик изображений/пар
означает обработанные попытки, а не число успешных предсказаний. ETA относится
только к текущему этапу; общий счётчик этапов не оценивает время всей очереди.
`semantic_first_rerun` после последнего сегментатора выводится отдельным этапом,
как и сборка CPU-отчёта. Порядок загрузки моделей и GPU-вычислений сохраняется.

`--progress on` принудительно включает бары, `--progress off` оставляет обычные
строки. По умолчанию `--progress auto`: бары для терминала, обычные строки для
перенаправленного лога. Флаг не входит в идентичность вычислений и не сбрасывает
нативный кэш. Уже работающий процесс использует прежний вывод; обновление
применяется при следующем запуске, прерывать рабочий прогон ради него не нужно.

Первая ошибка каждого компонента с одинаковым текстом сразу выводится в терминал
со ссылкой на полный JSON единицы. Повторения в зависимых маршрутах сохраняются
на диске и учитываются в `FAILED UNITS`, но не печатают тот же текст сотни раз.
Это число не равно количеству независимых сбоев моделей.

Для уже сохранённого запуска доступна диагностика без GPU и повторного inference:

```bash
python -m scripts.real_eval.semantic_diagnostics \
  --out runs/2026-10-18-semantic-run-001/smoke
```

Она показывает ошибки текущего отчёта и сохранённое время. При ошибках smoke
оценка времени всей очереди неполна: часть нужных вычислений могла не состояться.

```bash
python -u -m scripts.real_eval.semantic_routes run \
  --config /home/sasha/Facade_Change_Benchmark/runs/2026-10-18-semantic-config-001.json \
  --splits val test train --pairs-per-split 2 \
  --out /home/sasha/Facade_Change_Benchmark/runs/2026-10-18-semantic-run-001 \
  --smoke-first --resume
```

### Продолжение после первого сбоя 2026-10-18

Первый runner искал происхождение CD-моделей только в исходном temporal-run,
хотя `--reuse-run` мог содержать сохранённый контракт широкого запуска.
Теперь при отсутствии исходного происхождения используются только явно
указанные reuse-run с тем же prepared-манифестом и source-run. Проверяются
настройки, согласованность моделей, хеши файлов и метаданные готовых единиц.
Известный, но повреждённый исходный контракт не обходится этой проверкой.
Пороговые значения и протокол оценки не меняются.

У уже созданного JSON путь stock-моделей обновляется отдельной CPU-командой.
Она сохраняет остальные настройки и записывает новый файл; старый JSON,
prepared, веса и кэш не изменяются:

```bash
cd /home/sasha/Facade_Change_Benchmark
git pull --ff-only origin codex/2026-10-18-semantic-routes

python -m scripts.real_eval.semantic_routes repair-config \
  --config /home/sasha/Facade_Change_Benchmark/runs/2026-10-18-semantic-config-001.json \
  --out /home/sasha/Facade_Change_Benchmark/runs/2026-10-18-semantic-config-002.json

python -u -m scripts.real_eval.semantic_routes run \
  --config /home/sasha/Facade_Change_Benchmark/runs/2026-10-18-semantic-config-002.json \
  --splits val test train \
  --pairs-per-split 2 \
  --methods anychange dinov2 semantic_dino \
  --out /home/sasha/Facade_Change_Benchmark/runs/2026-10-18-semantic-run-001 \
  --smoke-first --resume
```

`repair-config` выводит выбранный путь или причину, почему он не выбран.
Если checkout отсутствует или найдено несколько подходящих, укажите точный
существующий `--stock-root` и новое имя выходного JSON. Наличие каталогов на
компьютере владельца проверяется самой командой, а не предполагается по имени.

Проверка кэша остаётся полной при первом чтении записи новым процессом.
Повторные чтения проверяют идентичность NPZ и JSON по файловым атрибутам;
изменение вызывает повторную проверку хешей. Память для повторно используемых
массивов ограничена 64 MiB. При оценке пары читаются только семантические scores
и, для stock layered-режима, raw_scores. Маски экземпляров SAM3 остаются в
архиве для диагностики. Формат и ключи нативного кэша сохранены; готовые SAM3,
DINO и дообученные MaskCLIP не пересчитываются из-за этого исправления.

Если нужен отдельный малый запуск для просмотра до полной очереди, можно
использовать самостоятельный smoke. Это необязательный дополнительный шаг:

```bash
python -u -m scripts.real_eval.semantic_routes smoke \
  --config /home/sasha/Facade_Change_Benchmark/runs/2026-10-18-semantic-config-001.json \
  --splits val test train --pairs-per-split 2 \
  --out /home/sasha/Facade_Change_Benchmark/runs/2026-10-18-semantic-smoke-001 \
  --resume
```

### Исправление загрузки LPOSS и SAM3 после smoke 2026-10-18

В присланном отчёте config003 все 396 неуспешных единиц относятся к двум
ошибкам и их зависимым маршрутам: 198 для LPOSS, 198 для SAM3. Это ошибки
инициализации, а не измеренное плохое качество моделей.

Старый PyTorch окружения LPOSS не поддерживает аргумент `weights_only`.
Для уже используемых локальных весов DINO разрешение legacy-загрузки задаётся
явно. Команда ниже создаёт новый JSON, меняет только `stock_lposs.trust_checkpoint`
и добавляет запись происхождения; пути config003 и остальные настройки сохраняются:

```bash
python -m scripts.real_eval.semantic_routes repair-config \
  --config runs/2026-10-18-semantic-config-003.json \
  --out runs/2026-10-18-semantic-config-004.json \
  --trust-lposs-checkpoint
```

SAM3 checkpoint содержит `backbone.vision_backbone.sam2_convs.*`, хотя текстовая
image-модель создаётся с `enable_inst_interactivity=False`. Это вспомогательная
ветвь: [официальный builder](https://github.com/facebookresearch/sam3/blob/7f473cfd983d5eb43040ff608f66bff0d7bdcb53/sam3/model_builder.py)
передаёт флаг в `add_sam2_neck`, а [neck](https://github.com/facebookresearch/sam3/blob/7f473cfd983d5eb43040ff608f66bff0d7bdcb53/sam3/model/necks.py)
создаёт её копированием `convs` только при включённой интерактивности.
Адаптер исключает только ключи этой отсутствующей ветви с существующим
соответствующим `convs`-параметром той же формы. После этого используется
`strict=True`: пропущенные обязательные веса, другие лишние ключи и несовпадающие
формы по-прежнему вызывают ошибку. Список исключённых ключей сохраняется в
`checkpoint_loading.omitted_inactive_keys`; исходный checkpoint не изменяется.

Перед общей очередью можно проверить только эти два сегментатора на одной VAL-паре
с быстрым CD, во всех словарях и трёх маршрутах:

```bash
python -u -m scripts.real_eval.semantic_routes smoke \
  --config runs/2026-10-18-semantic-config-004.json \
  --splits val --pairs-per-split 1 \
  --methods dinov2 --segmenters sam3 lposs_stock \
  --out runs/2026-10-18-semantic-run-001/loading-check \
  --progress on --resume
```

После успешной проверки основная команда `run --smoke-first --resume` использует
config004 и прежний основной `--out`. Поскольку файл адаптеров общий для всех
сегментаторов, его изменение меняет хеш семантических вычислений: прежние
семантические карты будут пересчитаны. Кэш исходного CD и CD на тех же RGB-кропах
сохраняет совместимость, включая дорогие вызовы AnyChange. Старые записи не удаляются.

В отчёте проверяются ошибки моделей, формы масок, порядок классов, исходные и
послойные маски SAM3, а также `estimate.json`. Пилот оценивает время, но не
обещает точную длительность полного прогона: загрузка, попадания в кэш и число
выделенных ROI влияют на стоимость. Результаты, загруженные из широкого прогона,
не выдаются за новый замер скорости inference.

Если модель не выделила ROI, smoke дополнительно использует фиксированный
центральный RGB-кроп только для проверки вызова и замера времени. Такой кроп
не входит в метрики; его выбор не зависит от разметки. Ошибка этого вызова также
блокирует автоматический полный запуск и сохраняется как `timing_probe` без метрик качества.

По умолчанию CD включает `anychange`, `dinov2`, `semantic_dino`. Для добавления
готовых MSDZip к той же очереди используется существующий реестр методов:

```bash
python -u -m scripts.real_eval.semantic_routes run \
  --config /home/sasha/Facade_Change_Benchmark/runs/2026-10-18-semantic-config-001.json \
  --splits val test train \
  --methods anychange dinov2 semantic_dino msdzip_abs msdzip_mod256 \
  --out /home/sasha/Facade_Change_Benchmark/runs/2026-10-18-semantic-run-001 \
  --smoke-first --resume
```

Для диагностики одного сегментатора доступен `--segmenters sam3` и аналогичные
ID из таблицы. Чтобы продолжить прерванный запуск, повторить его команду с тем
же `--out` и `--resume`. Готовые совместимые единицы не вычисляются повторно.
Для нового самостоятельного эксперимента выбирать новое имя результата.

## Кэш, пороги и результат

По умолчанию общий кэш находится рядом с prepared в `semantic-cache-v1`.
`--cache-dir` позволяет выбрать другой каталог. Ключ единицы зависит от входов,
конкретной модели/весов/настроек и словаря этой единицы. Добавление другого
метода не должно само по себе обесценивать готовые карты. При изменении промптов,
весов или исходных кадров соответствующие предсказания пересчитываются.

Перед модельными этапами выполняется CPU-проверка покрытия полного набора
готовыми картами: исходные пары, контрольные суммы, происхождение модели и
наличие сохранённых сегментаций. Эта стадия может читать и переносить карты из
широкого прогона, но не вычисляет отсутствующие предсказания. Благодаря этому
оценка оставшегося времени учитывает готовые карты всех 62 пар, а не только
нескольких пар smoke. В `estimate.json` отдельно показаны группы
`change_full`, `segment_full`, `segment_roi`, `change_roi`, проверенный кэш и
неизмеренные части работы. Неполное покрытие замеров не превращается в нулевое
время.

Из широкого прогона переиспользуются только завершённые совместимые карты после
проверки RGB, поддержки, происхождения модели и контрольных сумм. Сохранённая
скалярная CD-карта semantic DINO не заменяет поклассовую сегментацию снимка.
Для AnyChange и других методов с собственным бинарным решением сохраняется
исходная маска; её не заменяют порогом другой модели.

Для числовых CD-карт используется замороженная калибровка исходного прогона
на synthetic VAL clean H0 при целевом FPR 1%. `0.01` — уровень калибровки,
не универсальное значение порога карты. Реальный FPR может быть выше.
Параметры семантического отбора зафиксированы в конфигурации: DINO использует
свой multilabel-порог `segmenters.dino_semantic.confidence=0.5`, для остальных
по умолчанию `semantic.confidence=0.25`; `roi` задаёт геометрию и число регионов.
У фиксированного legacy MaskCLIP порог применяется к уверенности победившего
класса. Score разных моделей не считается одинаково откалиброванной
вероятностью. Настройки не подбираются на TEST.

В каталоге каждого результата, включая встроенный `smoke`, сохраняются:

- `report.html` и `assets/` — таблицы и галерея RGB, GT, предсказаний.
- `metrics.json`, `per_unit.csv`, `per_facade.csv`, `summary.csv`,
  `class_macro.csv` — метрики с раздельными split и способом усреднения.
- `coverage.csv`, `preflight.json`, `run.json` — покрытие, недоступные модели,
  ошибки и статус запуска; `gallery_errors.json` — ошибки визуализации.
- `estimate.json`, `timing_observations.json`, `timing.csv` — оценка оставшейся
  работы и сохранённые сведения о времени; реальные вызовы, импорт и чтение
  кэша различаются в наблюдениях.
- `sam3_instances.json`, `sam3_instances.csv` — исходные запросы, оценки и
  площади масок SAM3 до объединения; в HTML показываются до трёх крупнейших
  исходных масок для изображения и словаря. Число масок, занимающих большую часть
  изображения, помогает обнаружить слияние стены и окна, но большая площадь
  сама по себе не доказывает ошибку.

Полные исходные маски, поклассовые scores и служебные массивы остаются в общем
кэше; таблица диагностики указывает соответствующий артефакт. Предпросмотр
исходных масок отделён от результата объединения экземпляров и от послойной
обработки словаря.

Для докладов нужны отдельные таблицы сегментации и изменения, покрытие моделей,
время с разделением вычисления и кэша, а также одинаковые фасады для парных
сравнений. Полезны примеры: настоящее повреждение, освещение, ошибка совмещения,
дополнительное городское понятие, перекрытие стены и окна, пропуск ROI и
неподдерживаемый legacy-класс. Улучшение метрики — результат проверки, а не
предположение. Расширенный словарь и SAM3 включены в пилот уже на этом этапе.
