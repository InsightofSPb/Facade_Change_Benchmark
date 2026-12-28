"""Existing actual zstd/LZMA residual-byte compression maps.

Tile grid, codec options, stream overhead, and score scale are unchanged.
"""
from __future__ import annotations

import hashlib
import lzma
import platform
import time

import numpy as np

from .base import integer_option, rgb_images, validate_rgb_inputs


_COMPRESSION_METHODS = {
    "zstd_abs": ("zstd", "abs"),
    "zstd_mod256": ("zstd", "mod256"),
    "lzma_abs": ("lzma", "abs"),
    "lzma_mod256": ("lzma", "mod256"),
}


def rgb_residual(reference, source, representation):
    """Transform source minus reference after signed subtraction; return RGB uint8."""
    reference, source = rgb_images(reference, source)
    difference = source.astype(np.int16) - reference.astype(np.int16)
    if representation == "abs":
        return np.abs(difference).astype(np.uint8)
    if representation == "mod256":
        return np.remainder(difference, 256).astype(np.uint8)
    raise ValueError(f"Unknown RGB residual representation: {representation}")



class ResidualCompressionScorer:
    """Actual tile stream lengths, with fixed byte layout, grid, and score scale."""

    def __init__(self, method, compression_tile_size=32, compression_stride=16,
                 zstd_level=3, lzma_preset=3):
        codec, representation = _COMPRESSION_METHODS[method]
        self.tile_size = integer_option(compression_tile_size, "compression_tile_size", 1)
        self.stride = integer_option(compression_stride, "compression_stride", 1, self.tile_size)
        zstd_level = integer_option(zstd_level, "zstd_level", -131072, 22)
        lzma_preset = integer_option(lzma_preset, "lzma_preset", 0, 9)
        self.representation = representation
        self.raw_scores = None
        if codec == "zstd":
            try:
                import zstandard
            except ImportError as exc:
                raise RuntimeError("zstd scorers need zstandard: python -m pip install zstandard") from exc
            self._compressor = zstandard.ZstdCompressor(level=zstd_level, write_checksum=False,
                                                       write_content_size=True, write_dict_id=False)
            self.compress = self._compressor.compress
            codec_options = {"level": zstd_level, "checksum": False, "content_size": True,
                             "dictionary": None, "zstandard_version": zstandard.__version__}
        else:
            self.compress = lambda data: lzma.compress(data, format=lzma.FORMAT_XZ,
                                                     check=lzma.CHECK_CRC64, preset=lzma_preset)
            codec_options = {"preset": lzma_preset, "format": "XZ", "check": "CRC64"}
        self.metadata = {
            "method": method, "implementation_version": 1, "codec": codec, "output_kind": "score",
            "codec_options": codec_options, "representation": representation,
            "signal": "native uint8 RGB residual; int16 source-reference before abs or modulo 256",
            "byte_layout": "C-order interleaved RGB; no resize, color conversion, or oracle labels",
            "tile_size": self.tile_size, "stride": self.stride,
            "tile_grid": "top-left origins range(0,H,stride), range(0,W,stride); fixed square tiles",
            "support": "base geometric support only; unsupported RGB residual bytes replaced by zero",
            "boundary": "incomplete image-border tiles padded with neutral zero RGB bytes",
            "native_formula": "8 * len(compressed_tile_stream) / (tile_size * tile_size * 3)",
            "native_units": "bits per residual byte; includes codec headers and full neutral-padded tile denominator",
            "aggregation": "arithmetic mean of native tile bits-per-byte over every covering tile",
            "score_formula": "1-exp(-native_bits_per_byte/8); fixed monotone scale; no per-map normalization",
            "output": "float32 [0,1]; higher means less compressible residual; NaN outside geometric support",
            "raw_output": "float32 native bits per byte; NaN outside geometric support",
        }

    def __call__(self, reference_rgb, source_rgb, geometric_support):
        reference, source, support = validate_rgb_inputs(reference_rgb, source_rgb, geometric_support)
        residual = rgb_residual(reference, source, self.representation)
        residual[~support] = 0
        height, width = support.shape
        totals = np.zeros((height, width), dtype=np.float64)
        counts = np.zeros((height, width), dtype=np.uint32)
        tile = np.zeros((self.tile_size, self.tile_size, 3), dtype=np.uint8)
        denominator = tile.size
        for row in range(0, height, self.stride):
            end_row = min(row + self.tile_size, height)
            for col in range(0, width, self.stride):
                end_col = min(col + self.tile_size, width)
                tile.fill(0)
                tile[:end_row - row, :end_col - col] = residual[row:end_row, col:end_col]
                bpb = 8 * len(self.compress(tile.tobytes(order="C"))) / denominator
                totals[row:end_row, col:end_col] += bpb
                counts[row:end_row, col:end_col] += 1
        values = totals / counts
        self.raw_scores = values.astype(np.float32)
        self.raw_scores[~support] = np.nan
        scores = (-np.expm1(-values / 8)).astype(np.float32)
        scores[~support] = np.nan
        return scores


# CD-011 consumes the producer's grid. The legacy stride iterator above has
# different edge semantics and remains independent of these measurements.
C25_SIZE = 32
C25_SEED = 42
C25_PERMUTATION = (
    "PCG64 seeded by SHA256(ASCII decimal seed + ':' + window_id) as a "
    "big-endian integer, permutation(1024), SHA256 of little-endian uint32"
)


def _xz_version():
    import _lzma
    import ctypes

    try:
        version = ctypes.CDLL(getattr(_lzma, "__file__", None))
        version = version.lzma_version_string
        version.restype = ctypes.c_char_p
        return version().decode("ascii")
    except (OSError, AttributeError):
        return None


def _openzl(streams, spec):
    """A single independent frame with one or three explicit destinations."""
    from openzl import ext as zl

    if zl.LIBRARY_VERSION_NUMBER != 300:
        raise ValueError("Fixed graphs require openzl 0.3.0")
    spec.update(version="0.3.0", format_version=27, compression_level=3,
                compressed_checksum=True, content_checksum=True,
                permissive=False, min_stream_size=1, store_on_expansion=True)
    compressor = zl.Compressor()
    for key, value in ((zl.CParam.FormatVersion, 27),
                       (zl.CParam.CompressionLevel, 3),
                       (zl.CParam.CompressedChecksum, 1),
                       (zl.CParam.ContentChecksum, 1),
                       (zl.CParam.PermissiveCompression, 2),
                       (zl.CParam.MinStreamSize, 1)):
        compressor.set_parameter(key, value)
    terminal = zl.graphs.Zstd(compression_level=3)(compressor)
    routed = []

    class RGBGraph(zl.FunctionGraph):
        def function_graph_description(self):
            return zl.FunctionGraphDescription(
                name=f"rgb_{streams}", custom_graphs=[terminal],
                input_type_masks=[zl.TypeMask.Serial] * streams)

        def graph(self, state):
            for edge in state.edges:
                routed.append(edge.input.content_size)
                edge.set_destination(state.custom_graphs[0])

    graph = RGBGraph()
    compressor.select_starting_graph(compressor.register_function_graph(graph))

    def encode(data):
        routed.clear()
        ctx = zl.CCtx()
        ctx.ref_compressor(compressor)
        parts = np.frombuffer(data, np.uint8).reshape(streams, -1)
        frame = ctx.compress([zl.Input(zl.Type.Serial, p) for p in parts])
        if routed != [len(data) // streams] * streams:
            raise ValueError(f"OpenZL graph routing mismatch: {routed}")
        return frame

    def decode(frame):
        outputs = zl.DCtx().decompress(frame)
        if len(outputs) != streams:
            raise ValueError("Unexpected OpenZL stream count")
        return b"".join(item.content.as_bytes() for item in outputs)

    return encode, decode


def _decode_xz(frame):
    decoder = lzma.LZMADecompressor(format=lzma.FORMAT_XZ)
    result = decoder.decompress(frame)
    if not decoder.eof or decoder.unused_data:
        raise ValueError("Expected one complete XZ frame")
    return result


def window_codecs():
    """Describe requested graphs even when a binding cannot construct them."""
    specs = {}
    codecs = {}
    specs["xz"] = dict(library="Python lzma",
                       version=platform.python_version(),
                       liblzma=_xz_version(),
                       layout="interleaved", format="XZ", preset=3,
                       check="CRC64", terminal="LZMA2", available=True)
    codecs["xz"] = (
        lambda b: lzma.compress(b, format=lzma.FORMAT_XZ, preset=3,
                                check=lzma.CHECK_CRC64),
        _decode_xz)
    for layout in ("interleaved", "planar"):
        name = "zstd_" + layout
        spec = specs[name] = dict(library="zstandard", layout=layout,
                                  level=3, checksum=False, content_size=True,
                                  dictionary=None, terminal="Zstd")
        try:
            import zstandard as zstd

            spec.update(version=zstd.__version__, zstd=list(zstd.ZSTD_VERSION))
            codecs[name] = (
                zstd.ZstdCompressor(level=3, write_checksum=False,
                                    write_content_size=True,
                                    write_dict_id=False).compress,
                lambda b: zstd.ZstdDecompressor().decompress(
                    b, allow_extra_data=False))
            spec.update(available=True)
        except (ImportError, OSError, AttributeError, TypeError) as exc:
            spec.update(available=False, reason=f"{type(exc).__name__}: {exc}")
    for name, streams in (("openzl_joint", 1), ("openzl_separate", 3)):
        spec = specs[name] = dict(
            library="openzl.ext", streams=streams, terminal="Zstd(level=3)",
            layout="interleaved" if streams == 1 else "planar",
            graph="FunctionGraph: each serial input -> own Zstd terminal")
        try:
            codecs[name] = _openzl(streams, spec)
            spec.update(available=True)
        except (ImportError, OSError, AttributeError, ValueError,
                TypeError, RuntimeError) as exc:
            spec.update(available=False, reason=f"{type(exc).__name__}: {exc}")
    return specs, codecs


def measure_stream(data, codec):
    """Count the whole frame, including expansion, after exact decoding."""
    if len(data) != 3072:
        raise ValueError("Expected exactly 3072 residual bytes")
    encode, decode = codec
    start = time.perf_counter()
    frame = encode(data)
    encoded = time.perf_counter()
    try:
        restored = decode(frame)
    except Exception as exc:
        raise ValueError(f"Frame decoding failed: {exc}") from exc
    end = time.perf_counter()
    if not frame or restored != data:
        raise ValueError("Lossless round trip failed")
    size = len(frame)
    return dict(bytes=size, bits_per_rgb_pixel=8 * size / 1024,
                bits_per_input_byte=8 * size / 3072,
                input_sha256=hashlib.sha256(data).hexdigest(),
                frame_sha256=hashlib.sha256(frame).hexdigest(),
                encode_seconds=encoded - start, decode_seconds=end - encoded,
                round_trip=True)


def permute_rgb(tile, window_id, seed=C25_SEED):
    key = hashlib.sha256(f"{seed}:{window_id}".encode("ascii")).digest()
    rng = np.random.Generator(np.random.PCG64(int.from_bytes(key, "big")))
    order = rng.permutation(1024)
    identity = hashlib.sha256(order.astype("<u4").tobytes()).hexdigest()
    return tile.reshape(1024, 3)[order].reshape(tile.shape), identity


def _entropy(channel):
    counts = np.bincount(channel, minlength=256)
    probabilities = counts[counts > 0] / channel.size
    return float(-np.sum(probabilities * np.log2(probabilities)))


def _encoded_sample(rgb, layout, codec):
    if layout == "planar":
        rgb = rgb.transpose(2, 0, 1)
    return measure_stream(rgb.tobytes(), codec)


def _window_signals(tile, mask, row, specs, codecs):
    pixels = tile[mask]
    reason = None
    if not len(pixels):
        reason = "empty_visible_support"
    elif row["padded"]:
        reason = "padded"
    elif len(pixels) != 1024:
        reason = "partial_visible_support"
    row.update(input_sha256=hashlib.sha256(tile.tobytes()).hexdigest(),
               mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
               visible_pixels=len(pixels), visible_fraction=len(pixels) / 1024,
               permutation_exclusion=reason, eligible=reason is None,
               seed=C25_SEED, permutation_sha256=None, measurements={})
    values = {}
    samples = {"original": tile}
    if len(pixels):
        entropy = [_entropy(channel) for channel in pixels.T]
        values.update(mean_abs=float(pixels.mean()),
                      entropy=float(np.mean(entropy)))
        row["entropy_by_channel"] = entropy
    if reason is None:
        samples["permuted"], row["permutation_sha256"] = permute_rgb(
            tile, row["window_id"])
    for name in ("mean_abs", "entropy", *specs):
        result = row["measurements"][name] = dict(
            representation=specs.get(name, {}).get("layout", "visible_rgb"))
        if not len(pixels):
            result.update(status="excluded", reason=reason)
            continue
        if name in specs:
            if name not in codecs:
                result.update(status="unavailable",
                              reason=specs[name]["reason"])
                continue
            for key, rgb in samples.items():
                try:
                    result[key] = _encoded_sample(rgb, result["representation"], codecs[name])
                except Exception as exc:
                    raise ValueError(
                        f"{row['window_id']} {name} {key}: {exc}") from exc
            values[name] = result["original"]["bits_per_input_byte"]
            if reason is None:
                delta = (result["permuted"]["bytes"]
                         - result["original"]["bytes"])
                result.update(delta_bytes=delta,
                              delta_bits_per_rgb_pixel=8 * delta / 1024)
        result.update(status="completed", value=values[name])
    return values


def compression_maps(reference, source, visible, windows, specs, codecs, emit=None):
    """Without a diagnostic sink, measure only original frames, skipping permutation controls."""
    residual = rgb_residual(reference, source, "abs")
    if visible.dtype != bool or visible.shape != residual.shape[:2]:
        raise ValueError("Expected native boolean visibility")
    residual[~visible] = 0
    counts = np.zeros(visible.shape, np.uint16)
    signals = ("mean_abs", "entropy", *codecs) if emit is not None else codecs
    totals = {k: np.zeros(visible.shape, np.float64) for k in signals}
    h, w = visible.shape
    for window in windows:
        x, y, width, height = window["xywh"]
        area = np.s_[y:y + height, x:x + width]
        tile = np.zeros((C25_SIZE, C25_SIZE, 3), np.uint8)
        tile[:height, :width] = residual[area]
        if emit is None:
            if not visible[area].any():
                continue
            values = {name: _encoded_sample(tile, specs[name]["layout"], codec)["bits_per_input_byte"]
                      for name, codec in codecs.items()}
        else:
            mask = np.zeros(tile.shape[:2], bool)
            mask[:height, :width] = visible[area]
            row = dict(window_id=window["window_id"], xywh=window["xywh"],
                       pad_right=window["pad_right"],
                       pad_bottom=window["pad_bottom"],
                       padded=width < C25_SIZE or height < C25_SIZE,
                       edge=x == 0 or y == 0 or x + width == w or y + height == h)
            values = _window_signals(tile, mask, row, specs, codecs)
            emit(row)
        counts[area] += visible[area]
        for name, value in values.items():
            totals[name][area] += value * visible[area]
    if not np.array_equal(counts > 0, visible):
        raise ValueError("Incomplete CD-010 window coverage")
    scores = {}
    for name, total in totals.items():
        score = np.full(visible.shape, np.nan, np.float32)
        np.divide(total, counts, out=score, where=visible)
        scores[name] = score
    return scores, counts

