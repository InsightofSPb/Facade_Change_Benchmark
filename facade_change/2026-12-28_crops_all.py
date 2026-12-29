"""Cut all reviewed observations and project the same selections onto a smaller pair list."""
from __future__ import annotations

import argparse
import csv
import importlib
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

from . import history_features as histories, workflow
from .alignment_session import IDENTITY, artifact, load_session
from .io import finish_record, read_json, run_record, sha256, write_json

cache = importlib.import_module(".2026-12-28_alignment_cache", __package__)
DEFAULT_ROOT = Path.home() / "Facade_Change_Benchmark"


def check(ok, message):
    if not ok:
        raise ValueError(message)


def invoke(*args):
    code = workflow.main(list(map(str, args)))
    if code:
        raise RuntimeError(f"Этап {args[0]} {args[1]} завершился с кодом {code}.")


def subset(full, old, folder):
    """Use only the old pair list. Each new decision and exact geometry comes from full."""
    ids = {p["pair_id"] for p in old.pairs}
    check(ids and ids <= full.selected.keys(), "Часть малых пар отсутствует в полном выборе.")
    pairs = [p for p in full.pairs if p["pair_id"] in ids]
    image_ids = {str(p[k]) for p in pairs for k in ("reference_id", "source_id")}
    images = [r for r in full.manifest["images"] if str(r["image_id"]) in image_ids]
    previous = {str(r["image_id"]): r for r in old.manifest["images"]}
    check(len(images) == len(image_ids), "Не все снимки найдены.")
    for row in images:
        key = str(row["image_id"])
        check(key in previous and all(row.get(k) == previous[key].get(k)
                                      for k in IDENTITY if k != "split"),
              f"Подмена снимка или изменение метаданных для ID {key}.")
    before = {p["pair_id"]: p for p in old.pairs}
    moved = sum(before[p["pair_id"]]["split"] != p["split"] for p in pairs)
    changed = [p["pair_id"] for p in pairs if before[p["pair_id"]]["selected_method"] != p["selected_method"]]
    print(f"Малая выборка · {len(images)} фото · {len(ids)} пар · сменили часть {moved} · другой метод {changed}")
    prep = full.manifest["preparation"]
    source_path = Path(prep["manifest"])
    split = Path(prep["split_file"])
    check(prep["mode"] == "prepared" and prep["pair_policy"] == "first-anchor"
          and sha256(source_path) == prep["catalog_sha256"] and sha256(split) == prep["split_sha256"],
          "Изменились исходный манифест или зафиксированная разбивка.")
    source = read_json(source_path)
    assignments = read_json(split)["building_assignments"]
    check(all(assignments[r["building_id"]] == r["split"] for r in images), "Разбивка не совпадает.")
    parent = read_json(full.path / "run.json")["config"]
    origin = dict(full_selection_sha256=sha256(full.path / "run.json"),
                  original_subset_sha256=sha256(old.path / "run.json"),
                  full_manifest_sha256=parent["manifest_sha256"], split_sha256=prep["split_sha256"])
    key = histories.digest(origin)[:20]
    destination = folder / ".versions" / f"2026-12-28-subset-{key}"
    destination.parent.mkdir(exist_ok=True)
    if not destination.exists():
        info = dict(prep, mode="reviewed_subset", full_selection=str(full.path))
        anno = dict(source.get("source", {}))
        if anno.get("coco_json"):
            anno["coco_json"] = str((source_path.parent / anno["coco_json"]).resolve())
        manifest = dict(images=images, preparation=info, source=anno, categories=source.get("categories", []),
                        pairs=[p for p in full.manifest["pairs"]
                               if f'{p["reference_id"]}-{p["source_id"]}' in ids])
        with tempfile.TemporaryDirectory(prefix="2026-12-28-stage-", dir=destination.parent) as temp:
            stage = Path(temp) / destination.name
            stage.mkdir()
            name = "2026-12-28-manifest.json"
            write_json(stage / name, manifest)
            shutil.copyfile(split, stage / "split.json")
            digest = sha256(stage / name)
            cfg = dict(parent, **origin, manifest_sha256=digest, scope="reviewed_subset")
            record = run_record("reviewed_alignment_selection", cfg)
            write_json(stage / "inputs.json", dict(manifest=str(destination / name),
                       manifest_sha256=digest, images=images, preparation=info))
            write_json(stage / "pairs.json", pairs)
            counts = dict(Counter(p["selected_method"] for p in pairs))
            write_json(stage / "summary.json", dict(eligible_pairs=len(ids), chosen=len(ids),
                       pending=0, excluded=0, selected_by_method=counts, evaluation_ready=False))
            with (full.path / "review.csv").open("r", encoding="utf-8-sig", newline="") as src, \
                    (stage / "review.csv").open("w", encoding="utf-8", newline="") as dst:
                reader = csv.DictReader(src)
                writer = csv.DictWriter(dst, fieldnames=reader.fieldnames)
                writer.writeheader()
                writer.writerows(r for r in reader if r["pair_id"] in ids)
            finish_record(stage, record, "completed")
            stage.rename(destination)
    cfg = read_json(destination / "run.json")["config"]
    check(all(cfg.get(k) == v for k, v in origin.items())
          and sha256(destination / "split.json") == prep["split_sha256"],
          f"Уже существует другая версия {destination}. Данные не перезаписаны.")
    result = load_session(destination)
    check(result.pairs == pairs and result.selected.keys() == ids,
          "Решения в подвыборке отличаются от полного прогона.")
    for pid, row in result.selected.items():
        check(row["path"] == full.selected[pid]["path"] and row["method"] == full.selected[pid]["method"],
              f"Выбранная геометрия {pid} отличается от полной.")
    cache._point(folder / "selected-from-full", destination)
    print("Выбор по методам", dict(Counter(row["method"] for row in result.selected.values())))
    return result


def cut(session, root):
    folder = root / "crops"
    if (folder / "run.json").is_file():
        previous = read_json(folder / "run.json")
        cfg = previous.get("config", {})
        if (previous.get("layout") == "canonical_histories" and
                cfg.get("alignment_session") == str(session.path) and
                cfg["input_sha256"].get(str(session.path / "run.json")) == sha256(session.path / "run.json")):
            document, _ = histories._history_document(folder, histories.Fingerprints())
            settings = read_json(folder / document["report"] / "run.json")["config"]
            options = document["options"]
            if (not settings.get("limit_views") and
                    (options["tile_size"], options["stride"], options["min_valid_fraction"]) == (224, 192, .8)):
                for path, digest in cfg["input_sha256"].items():
                    check(sha256(path) == digest, f"Изменён вход сохранённой нарезки {path}")
                for relative, digest in previous["artifact_sha256"].items():
                    check(sha256(histories._inside(folder, relative)) == digest, f"Изменён кроп {relative}")
                print(f"Готовая нарезка проверена · {folder}")
                return
    summary = histories.prepare_histories(session.path, folder)
    histories.print_statistics(summary)
    check(not summary["failures"] and summary.get("index_path"),
          f"Проверьте журнал нарезки {summary.get('report', root)}")


def crop_rows(root, session):
    folder = root / "crops"
    rec = read_json(folder / "run.json")
    cfg = rec["config"]
    check(Path(cfg["alignment_session"]).resolve() == session.path
          and cfg["input_sha256"].get(str(session.path / "run.json")) == sha256(session.path / "run.json"),
          f"Кропы {folder} требуют обновления. Запустите prepare crops-all.")
    summary = read_json(artifact(folder, rec, "summary.json", {}))
    index = read_json(artifact(folder, rec, summary["index_path"], {}))
    allowed = importlib.import_module(".2026-12-29_cd_scope", __package__).parts()
    rows = [r for r in index["crops"] if r["split"] in allowed]
    covered = {r["pair_id"] for r in rows}
    missing = sorted(session.selected.keys() - covered)
    check(covered <= session.selected.keys(), "В индекс попала посторонняя пара.")
    print(f"{root.name} · с кропами {len(covered)}/{len(session.selected)} пар · "
          f"{len(rows)} пар кропов · без кропов {missing or 'нет'}")
    return rows


def compare_crops(full_rows, rows, ids):
    def signatures(data):
        return {r["dataset_crop_id"]: (r["split"], r["alignment_method"], r["bbox_canvas_xyxy"],
                                        r["source_image_sha256"], r["artifact_sha256"])
                for r in data if r["pair_id"] in ids}

    check(rows and signatures(rows) == signatures(full_rows),
          "Геометрия, разбиение, RGB или маски поддержки двух выборок расходятся.")
    print("Кропы и маски малой выборки совпадают с полным набором.")


def find_review(base):
    """Only import an unambiguous, complete export belonging to the current gallery."""
    root = base / "alignment"
    if (root / "selected/run.json").is_file():
        return None
    current = (root / "current").resolve(strict=True)
    summary = read_json(artifact(current, read_json(current / "run.json"), "summary.json", {}))
    matches = {}
    for folder in (root, base, base.parent, Path("/mnt/d")):
        for path in sorted(folder.glob("*review*.json")):
            try:
                data = read_json(path)
            except (OSError, ValueError):
                continue
            if not isinstance(data, dict) or data.get("key") != summary["review_key"]:
                continue
            choices = data.get("decisions")
            if (isinstance(choices, dict) and len(choices) == summary["eligible_pairs"] and
                    all(isinstance(d, dict) and (d.get("selected") or d.get("excluded")) for d in choices.values())):
                matches[histories.digest(data)] = path
    check(len(matches) <= 1, "Найдено несколько итоговых JSON. Укажите нужный через --review-file.")
    return next(iter(matches.values()), None)


def full_selection(base, review_file):
    root = base / "alignment"
    current = (root / "current").resolve(strict=True)
    if review_file:
        print("Импорт решений", review_file)
        invoke("prepare", "align-all", "--from-run", current, "--review-file", review_file.expanduser())
    if not (root / "selected/run.json").is_file():
        raise ValueError("Добавьте --review-file с путём к итоговому JSON полной галереи.")
    session = load_session(root / "selected")
    cfg = read_json(session.path / "run.json")["config"]
    prep = session.manifest["preparation"]
    check(Path(cfg["source_run"]).resolve() == current and cfg["source_run_sha256"] == sha256(current / "run.json"),
          "Выбор не соответствует alignment/current. Импортируйте JSON текущей галереи.")
    check(prep["mode"] == "prepared" and Path(prep["manifest"]).resolve() == (base / "prepared/manifest.json").resolve(),
          "Выбран другой набор подготовленных фотографий.")
    check(not any(p["review_status"] == "pending" for p in session.pairs), "В полной галерее остались pending.")
    return session


def prepare(root, review_file=None):
    base, small = root / "pipeline_full", root / "pipeline_full_tests"
    full = full_selection(base, review_file or find_review(base))
    old = load_session(small / "alignment/selected")
    with cache._lock(small / "alignment"):
        selected = subset(full, old, small / "alignment")
        for session, folder in ((full, base), (selected, small)):
            print(f"Нарезка · {folder.name} · выбрано {len(session.selected)}/{len(session.pairs)} пар")
            cut(session, folder)
        compare_crops(crop_rows(base, full), crop_rows(small, selected), selected.selected)


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="Parent of pipeline_full and pipeline_full_tests")
    cli.add_argument("--review-file", type=Path, help="Import this full gallery JSON before preparing crops")
    args = cli.parse_args(argv)
    try:
        prepare(args.root.expanduser().resolve(), args.review_file)
        return 0
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f"Нарезка остановлена · {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
