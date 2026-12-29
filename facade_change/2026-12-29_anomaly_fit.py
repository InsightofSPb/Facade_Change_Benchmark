"""Build the TRAIN patch bank or fit the Dinomaly2-B reconstruction modules."""
from __future__ import annotations

import argparse
from collections import defaultdict
import importlib
from pathlib import Path
import time

import numpy as np
from tqdm import tqdm

from .history_features import digest
from .io import read_json, sha256, write_json

assets = importlib.import_module(".2026-12-29_cd_extensions", __package__)
RunStore = importlib.import_module(".2026-10-14_temporal_experiment", __package__).RunStore
BATCH, EPOCHS, SEED = 8, 10, 42


def request(source, method, smoke):
    prepared = source / "cd/training/shared/augmentations"
    if not (prepared / "run.json").is_file():
        raise FileNotFoundError("Нужны готовые оригинальные кропы · workflow train cd-base --prepare-only")
    module = Path(__file__).parent / "methods/2026-12-29_anomaly.py"
    return dict(method=method, smoke=smoke, source=str(source), seed=SEED, batch=BATCH,
                epochs=(1 if smoke else EPOCHS) if method == "dinomaly2_b" else 0,
                device="cuda:0", settings=assets.options(source.parent, method),
                crops=sha256(source / "crops/run.json"), split=sha256(source / "crops/split.json"),
                prepared=sha256(prepared / "run.json"), index=sha256(prepared / "index.jsonl"),
                fit_code=sha256(__file__), model_code=sha256(module))


def normal_crops(prepared, split, limit, assignments):
    """Sample originals across reviewed buildings. Never infer normality from a CD label."""
    defect = [i for i, c in enumerate(prepared.data.categories) if c["name"].upper() != "ORNAMENT_INTACT"]
    if not defect:
        raise ValueError("Empty semantic target mapping")
    buildings = defaultdict(list)
    for row in prepared.records:
        if row["split"] != split or row["variant"]:
            continue
        photo = prepared.data.images[row["image_id"]]
        owner = photo.get("building_id")
        if photo.get("metadata_status") != "reviewed" or not owner:
            continue
        if assignments.get(owner) != split:
            raise ValueError(f"Different semantic and CD splits for {owner}")
        buildings[owner].append(row)
    candidates = []
    for owner, rows in buildings.items():
        rows.sort(key=lambda r: (prepared.data.images[r["image_id"]].get("year") or 9999,
                                 digest([SEED, r["sample_id"]])))
        candidates.extend((i, owner, row) for i, row in enumerate(rows))
    examples, records = [], []
    ordered = sorted(candidates, key=lambda x: (x[0], digest([SEED, x[1]])))
    for examined, (_, owner, row) in enumerate(tqdm(ordered, desc=f"Эталоны · {split.upper()}", unit="кроп"), 1):
        rgb, labels, valid = prepared.load(row)
        if any(labels[i].any() for i in defect):
            continue
        # Use a native central window, moving inside support if the original has padding.
        h, w = valid.shape
        y, x = (h - 224) // 2, (w - 224) // 2
        if min(x, y) < 0:
            raise ValueError("Original crop smaller than 224x224")
        if not valid[y:y+224, x:x+224].all():
            import cv2
            sums = cv2.integral(valid.astype(np.uint8))
            areas = sums[224:, 224:] - sums[:-224, 224:] - sums[224:, :-224] + sums[:-224, :-224]
            ys, xs = np.where(areas == 224**2)
            if not len(xs):
                continue
            index = np.argmin((ys - y)**2 + (xs - x)**2)
            y, x = int(ys[index]), int(xs[index])
        examples.append(rgb[y:y+224, x:x+224].copy())
        records.append(dict(building=owner, sample_id=row["sample_id"], image=row["source"]["image_sha256"],
                            year=prepared.data.images[row["image_id"]].get("year"),
                            image_id=str(row["image_id"]), xy=[x, y], rgb_sha256=row["rgb_sha256"], labels_sha256=row["labels_sha256"]))
        if limit and len(examples) >= limit:
            break
    if not examples:
        raise ValueError(f"Нет пригодных эталонов {split} · проверьте разметку и привязку зданий")
    print(f"{split.upper()} · {len(examples)} эталонов · {len(set(r['building'] for r in records))} зданий")
    return examples, records, len(ordered), examined


def reconstruction_loss(torch, inputs, outputs, fraction=None):
    """Global cosine with the author's loose-loss gradient weighting during training."""
    cosine = torch.nn.functional.cosine_similarity
    losses = []
    for a, b in zip(inputs, outputs):
        if fraction is not None:
            with torch.no_grad():
                error = 1 - cosine(a, b, dim=1, eps=1e-8)
                k = max(1, int(error.numel() * (1 - fraction)))
                cutoff = error.flatten().topk(k).values[-1]
                easy = (error < cutoff)[:, None]
            b.register_hook(lambda grad, mask=easy: torch.where(mask, grad * .1, grad))
        losses.append(1 - cosine(a.flatten(1), b.flatten(1), dim=1))
    return torch.stack(losses).mean(dim=0)


def train(model_api, torch, config, samples, records, store, save):
    device, settings = config["device"], config["settings"]
    model, layers = model_api.build_dinomaly(settings, device)
    optim = model_api.upstream_module(settings["source_root"], "optimizers", "StableAdamW")
    rates = (2e-4, 2e-3, 2e-3)
    groups = [layers[0][0], layers[0][1], layers[1]]
    optimizer = optim.StableAdamW([dict(params=g.parameters(), lr=lr) for g, lr in zip(groups, rates)],
                                 lr=rates[-1], weight_decay=1e-4, eps=1e-10)
    rng = np.random.default_rng(SEED)
    best, step = float("inf"), 0
    history = []
    last = store.out / "2026-12-29-last.pt"
    if last.exists():
        state = torch.load(last, map_location="cpu", weights_only=True)
        layers.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        history, step = state["history"], state["step"]
        best, best_epoch = state["best"], state["best_epoch"]
        rng.bit_generator.state = state["numpy_rng"]
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
        print("Dinomaly2-B · продолжаем после эпохи", len(history))
    for epoch in range(len(history) + 1, config["epochs"] + 1):
        started = time.monotonic()
        model.train()
        model.encoder.eval()
        indices = rng.permutation(len(samples["train"]))
        losses = []
        bar = tqdm(range(0, len(indices), BATCH), desc=f"Dinomaly2-B · {epoch}/{config['epochs']}", unit="батч")
        for start in bar:
            batch = [samples["train"][i] for i in indices[start:start+BATCH]]
            batch = [img[:, ::-1] if rng.random() < .5 else img for img in batch]
            for group, lr in zip(optimizer.param_groups, rates):
                group["lr"] = lr * min(1., (step + 1) / 100)
            optimizer.zero_grad(set_to_none=True)
            a, b = model(model_api.normalized(batch, device))
            loss = reconstruction_loss(torch, a, b, min(.9, step * .9 / 1000)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(layers.parameters(), .1, error_if_nonfinite=True)
            optimizer.step()
            losses.append(loss.item())
            step += 1
            bar.set_postfix(loss=f"{losses[-1]:.5f}")
        model.eval()
        errors = defaultdict(list)
        with torch.inference_mode():
            for i in range(0, len(samples["val"]), BATCH):
                batch = samples["val"][i:i+BATCH]
                a, b = model(model_api.normalized(batch, device))
                values = reconstruction_loss(torch, a, b).cpu().tolist()
                for row, value in zip(records["val"][i:i+BATCH], values):
                    errors[row["building"]].append(value)
        score = float(np.mean([np.mean(values) for values in errors.values()]))
        if not np.isfinite(score):
            raise ValueError("Non-finite Dinomaly2-B reconstruction loss")
        if score < best:
            best, best_epoch = score, epoch
            save({"state_dict": layers.state_dict(), "epoch": epoch, "step": step, "val_loss": score})
        elapsed = time.monotonic() - started
        history.append(dict(epoch=epoch, train_loss=float(np.mean(losses)), val_loss=score, seconds=elapsed))
        save(dict(state_dict=layers.state_dict(), optimizer=optimizer.state_dict(), epoch=epoch, step=step,
                  val_loss=score, history=history, best=best, best_epoch=best_epoch,
                  numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state(device)), last=True)
        store.event("epoch_completed", step=step, **history[-1])
        print(f"Dinomaly2-B · VAL cosine loss {score:.6f} · {elapsed:.1f} с · шагов {step}", flush=True)
    return dict(steps=step, criterion="minimum VAL building macro cosine reconstruction loss",
                epochs=history, best_epoch=best_epoch, val_reconstruction_loss=best,
                trainable=sum(p.numel() for p in layers.parameters()))


def run(source, folder, name, smoke):
    import torch

    from .segmentation.data import PreparedData
    from .segmentation.prepared import PreparedAugmentations

    api = importlib.import_module(".methods.2026-12-29_anomaly", __package__)
    atomic = importlib.import_module(".research.2026-10-25_history_models", __package__).atomic_checkpoint
    config = request(source, name, smoke)
    trained = name == "dinomaly2_b"
    store = RunStore(folder, config, resume=(folder / "request.json").exists())
    store.record["kind"] = "cd_anomaly_fit" if trained else "cd_anomaly_bank"
    try:
        torch.manual_seed(SEED)
        device = config["device"]
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        data = PreparedData(source / "crops", coco_background=True)
        prepared = PreparedAugmentations(source / "cd/training/shared/augmentations", data)
        assignments = read_json(source / "crops/split.json")["building_assignments"]
        limits = {"train": 16 if smoke else (0 if trained else 128)}
        if trained:
            limits["val"] = 4 if smoke else 0
        samples, records, candidates, examined = {}, {}, {}, {}
        for part, limit in limits.items():
            samples[part], records[part], candidates[part], examined[part] = normal_crops(
                prepared, part, limit, assignments)
        store.contract(dict(settings=config, torch=str(torch.__version__), inputs=records, test_used=False,
                            normal_rule="reviewed building, original with no class except ORNAMENT_INTACT",
                            horizontal_flip_probability=.5 if trained else 0))
        target = folder / assets.FITTED[name]

        from PIL import Image, ImageDraw

        sheet = Image.new("RGB", (4 * 168, 4 * 192), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (image, row) in enumerate(zip(samples["train"][:16], records["train"])):
            x, y = 168 * (i % 4), 192 * (i // 4)
            sheet.paste(Image.fromarray(image).resize((164, 164)), (x, y))
            label = f"{i+1} {row['building']} {row['year']}".encode("ascii", "replace").decode()
            draw.text((x, y + 166), label[:27], fill="black")
        preview = folder / "2026-12-29-normal-candidates.jpg"
        sheet.save(preview, quality=91)
        print("Кандидаты TRAIN · отсутствие разметки не гарантирует исправность", preview)
        last_path = folder / "2026-12-29-last.pt"

        def save(payload, last=False):
            atomic(torch, last_path if last else target, payload)

        if trained:
            summary = train(api, torch, config, samples, records, store, save)
        else:
            settings = config["settings"]
            assets.verify(settings)
            owners = [r["building"] for r in records["train"]]
            if len(set(owners)) < 2:
                raise ValueError("Для банка TRAIN нужны эталоны хотя бы с двух зданий")
            model, _ = api._load_dino(settings["source_root"], settings["checkpoint_path"])
            model = api._freeze(model, device)
            with torch.inference_mode():
                images = samples["train"]
                tokens = torch.cat([api.tokens(model, images[i:i+BATCH], device).cpu()
                                    for i in tqdm(range(0, len(images), BATCH), desc="Банк AnomalyDINO")])
            save({"tokens": tokens, "buildings": owners, "origins": records["train"]})
            summary = dict(patch_count=tokens.shape[0] * tokens.shape[1])
        excluded = {p: examined[p] - len(records[p]) for p in records}
        print("Исключено среди проверенных", excluded, "Всего проверено", examined)
        summary.update(excluded=excluded, contact_sheet=preview.name, normality_confirmed=False,
                       independent_train_images=len({r["image"] for r in records["train"]}), samples={part: len(rows) for part, rows in records.items()},
                       full_epochs=EPOCHS, candidates=candidates, examined=examined,
                       peak_gib=torch.cuda.max_memory_allocated(device) / 2**30)
        if request(source, name, smoke) != config:
            raise ValueError("Данные изменились во время подготовки эталонов")
        write_json(folder / "summary.json", summary)
        store.finish("completed", summary=summary, artifact_sha256={
            p.name: sha256(p) for p in (preview, target, last_path, folder / "experiment_contract.json",
                                        folder / "summary.json") if p.is_file()})
        print(f"{name} · пик {summary['peak_gib']:.2f} GiB · {target}")
    except BaseException as exc:
        store.finish("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc))
        raise
    finally:
        store.close()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("folder", type=Path)
    cli.add_argument("name", choices=assets.FITTED)
    cli.add_argument("--smoke", action="store_true")
    args = cli.parse_args()
    run(args.source, args.folder, args.name, args.smoke)
