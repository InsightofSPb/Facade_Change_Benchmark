"""Lazy method registry for the common H0/H1 runner.

Only the requested adapter is imported. Native masks retain their own decision
rule; a registry entry never substitutes a continuous proxy for that mask.
"""
from __future__ import annotations

import importlib


LEGACY_METHODS = (
    "rgb_diff", "ssim", "zstd_abs", "zstd_mod256", "lzma_abs", "lzma_mod256",
    "msdzip_abs", "msdzip_mod256",
)
EXTERNAL_METHODS = (
    "lpips", "dinov2", "rscd_cmu", "rscd_diff_cmu", "rscd_pscd", "anychange", "geoscd",
    "jpegls_abs", "jpegls_mod256", "h264_rgb", "arib_bps_abs", "arib_bps_mod256", "bcm_net_rgb",
    "semantic_dino",
)
ALL_METHODS = LEGACY_METHODS + EXTERNAL_METHODS

# Run in an isolated crop-benchmark process, never on synthetic H0/H1 records.
ALIGNED_METHODS = ("anomalydino", "anomalydino_train", "anomalydino_history", "dinomaly2_b", "gescf")

LEGACY_OPTIONS = {
    "compression_tile_size", "compression_stride", "zstd_level", "lzma_preset",
    "checkpoint_path", "device", "dataset_fingerprint", "trust_checkpoint", "evaluation_split",
}
MSDZIP_OPTIONS = {"layout", "allow_row_weights"}

_EXTERNAL_ADAPTERS = {
    "lpips": ("lpips", "LPIPSScorer"),
    "dinov2": ("dinov2", "DINOv2Scorer"),
    "semantic_dino": ("2026-10-14_semantic_dino", "SemanticDINOScorer"),
    "rscd_cmu": ("rscd", "RSCDScorer"),
    "rscd_diff_cmu": ("rscd", "RSCDScorer"),
    "rscd_pscd": ("rscd", "RSCDScorer"),
    "anychange": ("anychange", "AnyChangeScorer"),
    "geoscd": ("geoscd", "GeoSCDScorer"),
    "jpegls_abs": ("lossless", "ClassicalCodecScorer"),
    "jpegls_mod256": ("lossless", "ClassicalCodecScorer"),
    "h264_rgb": ("lossless", "ClassicalCodecScorer"),
    "arib_bps_abs": ("arib_bps", "ArIBScorer"),
    "arib_bps_mod256": ("arib_bps", "ArIBScorer"),
    "bcm_net_rgb": ("bcm_net", "BCMScorer"),
}


def validate_legacy_options(options):
    unknown = set(options) - LEGACY_OPTIONS
    if unknown:
        raise ValueError(f"Unknown scorer options: {', '.join(sorted(unknown))}")


def make_method(method, **options):
    """Build one adapter; labels and evaluation visibility are never options."""
    if not isinstance(method, str) or method not in ALL_METHODS:
        raise ValueError(f"Unknown change scorer: {method}")
    if method in LEGACY_METHODS:
        validate_legacy_options(set(options) - MSDZIP_OPTIONS if method.startswith("msdzip_") else options)
        if method in {"rgb_diff", "ssim"}:
            from .rgb import RGBScorer
            return RGBScorer(method)
        if method.startswith("msdzip_"):
            from .msdzip import MSDZipScorer
            return MSDZipScorer(method.removeprefix("msdzip_"), **{
                key: value for key, value in options.items()
                if key in {"checkpoint_path", "device", "dataset_fingerprint", "trust_checkpoint",
                           "evaluation_split", *MSDZIP_OPTIONS}
            })
        from .compression import ResidualCompressionScorer
        return ResidualCompressionScorer(method, **{
            key: value for key, value in options.items()
            if key in {"compression_tile_size", "compression_stride", "zstd_level", "lzma_preset"}
        })
    name, class_name = _EXTERNAL_ADAPTERS[method]
    module = importlib.import_module(f".{name}", __package__)
    adapter = getattr(module, class_name)
    if method.startswith(("rscd_", "jpegls_", "arib_bps_")) or method in {"h264_rgb", "bcm_net_rgb"}:
        return adapter(method=method, **options)
    return adapter(**options)


def aligned_scorer(method, settings):
    if method not in ALIGNED_METHODS:
        raise ValueError(f"Unknown aligned crop method: {method}")
    if method == "gescf":
        return importlib.import_module(".2026-12-29_gescf", __package__).GeSCF(settings)
    module = importlib.import_module(".2026-12-29_anomaly", __package__)
    if method == "dinomaly2_b":
        return module.DinomalyPair(settings)
    return module.AnomalyDINO(method, settings)
