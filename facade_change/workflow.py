"""Prepare data -> optionally train models -> benchmark -> build galleries.

Choose a stage and task; use --help on that task for its inputs and options.
Reuse saved data, checkpoints and maps to continue from the required stage.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib import import_module
import json
import subprocess
import sys


@dataclass(frozen=True)
class Command:
    module: str
    help: str
    prefix: tuple = ()
    required: tuple = ()
    forbidden: tuple = ()
    legacy_process: bool = False


CORE = "facade_change.cli"
SEGMENTATION = "facade_change.segmentation.__main__"
REAL = "scripts.real_eval.real_temporal_night"
ROBUSTNESS = "scripts.real_eval.real_robustness"

COMMANDS = {
    "prepare": {
        "cd-results": Command("facade_change.2026-12-29_cd_results",
                              "Record VAL history results and select the fitted 5% models without retraining"),
        "agentic-index": Command("facade_change.agentic.cli", "Local causal observation embeddings", ("index",)),
        "dataset": Command("facade_change.dataset_setup", "COCO, reviewed identities and facade-disjoint splits"),
        "align": Command(CORE, "Align original RGB pairs", ("batch",)),
        "align-all": Command("facade_change.2026-12-27_align_all",
                             "Compare every alignment method on the same pairs, with CUDA inference"),
        "crops-all": Command("facade_change.2026-12-28_crops_all",
                             "Cut full data and synchronize a reviewed subset without inference"),
        "crop-histories": Command("facade_change.history_features", "Canonical multi-year RGB crop tracks from saved alignment", ("prepare",)),
        "history-features": Command("facade_change.history_features", "Frozen DINOv2 features and year-aware crop sequences", ("embed",)),
        "history-targets": Command("facade_change.research.2026-10-25_history_targets",
                                   "Project target-class COCO masks into saved histories; retain unknown areas"),
        "targets": Command("facade_change.research.2026-10-25_history_targets",
                           "Shared target masks for --features histories or --crops pairs"),
        "temporal-embeddings": Command("facade_change.research.2026-10-25_history_models",
                                       "Apply trained history encoders to cached features", ("evaluate",)),
        "synthetic": Command(CORE, "Controlled H0/H1 cases from reviewed RGB crops", ("h0h1",)),
        "history": Command(CORE, "Five-frame synthetic histories and matched controls", ("prepare-history",)),
        "augmentations": Command(SEGMENTATION, "Fixed segmentation crops and augmentations", ("--prepare-only",),
                                 forbidden=("--evaluate-run",)),
        "transitions": Command(CORE, "Aligned real transition candidates for review", ("mine-transitions",)),
        "real-audit": Command(REAL, "Inventory existing real histories and alignment", ("audit",)),
        "real": Command(REAL, "Prepare reviewed real history crops from an audit", ("prepare",)),
        "robustness": Command(ROBUSTNESS, "Prepare real observation-variation controls", ("prepare",)),
    },
    "train": {
        "cd-base": Command("facade_change.cd_dino_variants_and_rscd_finetuning",
                           "Train MSDZip ABS, three semantic DINOv2 and two RSCD models on one GPU"),
        "cd-history": Command("facade_change.2026-12-28_cd_history",
                              "Train temporal classifiers and spatial models on the full crop histories"),
        "classifier-thresholds": Command("facade_change.2026-12-29_classifier_thresholds",
                                         "Refit 12 history classifiers at six area cutoffs and compare on VAL",
                                         ("train",)),
        "spatial-change": Command("facade_change.research.2026-10-25_spatial_change",
                                  "Pair, mean and ConvGRU spatial change masks", ("train",)),
        "history-models": Command("facade_change.research.2026-10-25_history_models",
                                  "Pair/pooled classifiers, GRU and temporal Transformer", ("train",)),
        "segmentation": Command(SEGMENTATION, "Train DINOv2 or MaskCLIP on prepared augmentations",
                                forbidden=("--prepare-only", "--evaluate-run")),
        "msdzip": Command(CORE, "Train 9x9 MSDZip on TRAIN H0 RGB residuals",
                          ("msdzip-train", "--layout", "blocks9")),
        "arib": Command(CORE, "Adapt ArIB-BPS on TRAIN H0 residuals", ("arib-train",)),
        "bcm": Command(CORE, "Adapt BCM-Net on TRAIN H0 RGB tiles", ("bcm-train",)),
    },
    "benchmark": {
        "agentic": Command("facade_change.agentic.cli", "New RGB pairs, persistent regions and bounded Qwen tools", ("run",)),
        "cd-all": Command("facade_change.2026-12-28_cd_all",
                          "Pair CD and histories. Filter with --methods or --exclude-methods. Use --pairs-only to skip histories."),
        "seg-all": Command("facade_change.2026-12-29_seg_all",
                           "Segmentation TRAIN/VAL, timing estimate, smoke or separate frozen CLIP evaluation"),
        "crops": Command("facade_change.crop_benchmark", "RGB exports with VAL calibration or archived augmented controls"),
        "spatial-change": Command("facade_change.research.2026-10-25_spatial_change",
                                  "Shared spatial evaluation with DINO and AnyChange baselines", ("evaluate",)),
        "history-scores": Command("facade_change.research.2026-10-25_history_models",
                                  "Cached previous/earliest/history cosine scores and review table", ("score",)),
        "history-models": Command("facade_change.research.2026-10-25_history_models",
                                  "Frozen temporal models, validation thresholds and facade statistics", ("evaluate",)),
        "synthetic": Command(CORE, "Compare methods on fixed H0/H1 cases", ("h0h1-benchmark",)),
        "real": Command(REAL, "PREVIOUS / EARLIEST / HISTORY with frozen models", ("run",)),
        "pilot": Command(REAL, "Bounded real-pair and history pilot", ("pilot",)),
        "robustness": Command(ROBUSTNESS, "Score an explicitly reviewed robustness selection", ("run",)),
        "semantic": Command("scripts.real_eval.semantic_routes", "Run configured semantic routes", ("run",)),
        "segmentation": Command(SEGMENTATION, "Evaluate a saved segmentation checkpoint",
                                required=("--evaluate-run",), forbidden=("--prepare-only",)),
        "metrics": Command("scripts.real_eval.real_gt_metrics", "Evaluate saved maps against annotation transitions",
                           legacy_process=True),
        "calibration": Command("scripts.real_eval.real_gt_calibration", "Calibrate saved real-GT maps with explicit folds",
                               legacy_process=True),
        "real-lofo": Command(REAL, "Real VAL LOFO and pairwise combinations from saved maps", ("calibrate",)),
        "final-fpr": Command("scripts.real_eval.real_final_fpr", "Compare components and AND/OR at final FPR budgets",
                             legacy_process=True),
        "fusion": Command("scripts.real_eval.temporal_fusion", "Frozen component-threshold fusion on synthetic VAL"),
        "temporal-snapshot": Command("facade_change.research.temporal_quick_report",
                                     "CPU metrics and coverage from a snapshot of saved synthetic VAL units"),
        "semantic-updates": Command("scripts.real_eval.2026-10-19_semantic_updates", "Cache-only reconstructable C,V updates"),
        "continuous-updates": Command("scripts.real_eval.2026-10-19_continuous_semantic_updates",
                                      "Cache-only raw-pair or directed-delta event fusion"),
    },
    "gallery": {
        "cd-diagnostics": Command("facade_change.2026-12-29_cd_diagnostics",
                                  "Audit saved pair masks, score ranges and class-conditioned CD on CPU"),
        "classifier-thresholds": Command("facade_change.2026-12-29_classifier_thresholds",
                                         "Compare six area cutoffs using saved classifiers only", ("gallery",)),
        "classifier-balance": Command("facade_change.2026-12-29_classifier_balance",
                                      "Check TRAIN/VAL event balance and saved classifier metrics without inference"),
        "class-balance": Command("facade_change.2026-12-28_class_balance",
                                 "Report TRAIN/VAL class balance before and after the saved cd-base augmentations"),
        "agentic": Command("facade_change.agentic.cli", "Saved image evidence, tool trace and costs", ("report",)),
        "spatial-change": Command("facade_change.research.2026-10-25_spatial_change",
                                  "Rebuild spatial comparisons from saved maps", ("gallery",)),
        "sheets": Command("facade_change.gallery.report_sheets", "Compose pair and chronology sheets from saved report panels"),
        "lofo": Command("facade_change.gallery.lofo", "Render saved real-VAL LOFO decisions with mask/count verification"),
        "histories": Command(CORE, "Review saved synthetic and real transition histories", ("review-transitions",)),
        "real": Command(REAL, "Rebuild the real-history HTML report and tables", ("report",)),
        "real-crops": Command("scripts.real_eval.real_temporal_gallery", "Build the saved real-VAL crop gallery"),
        "robustness": Command(ROBUSTNESS, "Review prepared robustness crops before inference", ("review",)),
        "robustness-results": Command(ROBUSTNESS, "Report saved robustness results", ("report",)),
        "comparison": Command("data_analysis.__main__", "Offline gallery/recall analysis of the fixed six-method benchmark"),
        "errors": Command("scripts.real_eval.2026-10-20_semantic_error_audit", "Audit a frozen directed-delta result"),
        "bundle": Command("facade_change.gallery.history_bundle", "Package prepared real histories for the atlas"),
        "atlas": Command("facade_change.gallery.atlas", "Build or serve the local atlas from a saved bundle"),
    },
}

STAGES = {
    "prepare": "Data, splits, alignment, crops and synthetic controls",
    "train": "Optional training; skip for frozen or zero-shot models",
    "benchmark": "Inference, saved-map evaluation and calibration",
    "gallery": "Review, reports and the atlas from saved artifacts",
}


def parser():
    result = argparse.ArgumentParser(
        prog="facade workflow", description=__doc__, allow_abbrev=False,
        epilog="Use STAGE TASK --help for the existing task options. "
               "See docs/2026-10-24-main-workflow.md for inputs and outputs.")
    stages = result.add_subparsers(dest="stage", required=True)
    result.add_argument(
        "--dry-run", action="store_true",
        help="Print dispatch without importing a backend; place before STAGE")
    stages.add_parser(
        "agentic", add_help=False,
        help="Pair tools, QA, WWW and inspection through the existing agentic CLI")
    for stage, commands in COMMANDS.items():
        group = stages.add_parser(stage, help=STAGES[stage], description=STAGES[stage], allow_abbrev=False)
        tasks = group.add_subparsers(dest="task", required=True)
        for name, command in commands.items():
            tasks.add_parser(name, help=command.help.replace("%", "%%"), add_help=False, allow_abbrev=False)
    return result


def _plan(stage, task, module, arguments):
    print(json.dumps({
        "stage": stage, "task": task, "backend": module,
        "arguments": arguments, "execution": "not_started",
        "validation": (
            "dispatch_only; use backend check/preflight "
            "for data and model compatibility"),
    }, ensure_ascii=False, indent=2))
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    dry_run = argv[:1] == ["--dry-run"]
    if dry_run:
        argv = argv[1:]
    cli = parser()
    if argv[:1] == ["agentic"]:
        module = "facade_change.agentic.cli"
        if dry_run:
            return _plan("agentic", None, module, argv[1:])
        result = import_module(module).main(argv[1:])
        return 0 if result is None else result
    # Only consume the stage/task here: their owner parses every remaining flag,
    # including --help, repeated options and values with spaces, exactly once.
    selected = cli.parse_args(argv[:2])
    command = COMMANDS[selected.stage][selected.task]
    arguments = argv[2:]
    explicit = {arg.split("=", 1)[0] for arg in arguments if arg.startswith("--")}
    if not {"--help", "-h"}.intersection(arguments):
        missing = set(command.required) - explicit
        forbidden = set(command.forbidden) & explicit
        if missing:
            cli.error(f"{selected.stage} {selected.task} requires {', '.join(sorted(missing))}")
        if forbidden:
            cli.error(f"Options belong to a different stage: {', '.join(sorted(forbidden))}")
    forwarded = [*command.prefix, *arguments]
    if dry_run:
        return _plan(selected.stage, selected.task, command.module, forwarded)
    if command.legacy_process:
        # These saved-evaluator sources are fingerprinted by frozen analyses.
        # Preserve their no-argument main() and ordinary process exit behavior.
        return subprocess.run([sys.executable, "-m", command.module, *forwarded], check=False).returncode
    result = import_module(command.module).main(forwarded)
    return 0 if result is None else result


if __name__ == "__main__":
    raise SystemExit(main())
