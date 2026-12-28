"""C2.1: independent 9x9 RGB residual blocks with the pinned MSDZip weights."""
from __future__ import annotations

import math

import numpy as np


SIDE = 9
BLOCK_BATCH = 16
VERSION = "msdzip-blocks9-v1"


def byte_offsets(support):
    """Native RGB byte addresses in block order. A gap or padding is always -1."""
    if support.dtype != bool or support.ndim != 2 or not support.any():
        raise ValueError("Block MSDZip requires nonempty boolean support")
    height, width = support.shape
    pixels = np.arange(support.size).reshape(support.shape)
    pixels[~support] = -1
    padded = np.pad(pixels, ((0, -height % SIDE), (0, -width % SIDE)), constant_values=-1)
    tiles = padded.reshape(padded.shape[0] // SIDE, SIDE, -1, SIDE).transpose(0, 2, 1, 3)
    addresses = tiles.reshape(-1, SIDE * SIDE, 1) * 3 + np.arange(3)
    return addresses.clip(min=-1).reshape(len(addresses), -1)


def _contexts(flat, tiles, rows, columns, timesteps):
    # A missing pixel (including right padding) breaks the local run. Mask
    # before gathering so that neither gaps nor the target byte can be read.
    starts = np.maximum.accumulate(np.where(tiles < 0, np.arange(1, tiles.shape[1] + 1), 0), axis=1)
    offsets = columns[:, None] + np.arange(-timesteps, 0)
    active = offsets >= starts[rows, columns, None]
    previous = tiles[rows[:, None], np.maximum(offsets, 0)]
    contexts = np.zeros(offsets.shape, dtype=np.uint8)
    contexts[active] = flat[previous[active]]
    return contexts


def windows(residual, support, positions, timesteps):
    """Select the same native training targets used by the row protocol."""
    tiles = byte_offsets(support)
    positions = np.asarray(positions, dtype=np.int64)
    if (support.shape != residual.shape[:2] or np.any(positions < 0)
            or np.any(positions >= residual.size) or not support.ravel()[positions // 3].all()):
        raise ValueError("Sampled block target byte lies outside native support")
    y, x = np.divmod(positions // 3, support.shape[1])
    rows = (y // SIDE) * math.ceil(support.shape[1] / SIDE) + x // SIDE
    columns = ((y % SIDE) * SIDE + x % SIDE) * 3 + positions % 3
    return _contexts(residual.ravel(), tiles, rows, columns, timesteps), residual.ravel()[positions]


def predict_groups(model, contexts):
    """Vectorize the upstream empty-cache forward across groups AND tokens.

    V_map has different weights per lane. Its bmm can process all tokens of all
    independent windows together along the second axis, with no lane mixing.
    The shared FFN still receives sequences of length 1 as in MixedModel.
    """
    import torch

    groups, lanes, steps = contexts.shape
    if lanes != model.batchsize or steps != model.timesteps:
        raise ValueError("Wrong block input shape for MSDZip checkpoint")
    x = model.embedding(contexts.transpose(0, 1)).sigmoid().reshape(lanes, groups, -1)
    for i in range(model.layers):
        bank, linear = model.mlp[2 * i], model.mlp[2 * i + 1]
        tokens = bank.layernorm1(x.reshape(lanes, -1, bank.vocab_dim))
        mixed = torch.nn.functional.gelu(bank.layernorm2(bank.V_map(tokens)))
        update = linear(((tokens + mixed) / 2).reshape(lanes * groups, 1, -1))
        weight = model.W1[i].sigmoid()
        x = update.reshape_as(x) * weight + x * (1 - weight)
    return model.lin(x[:, :, -model.hidden_dim:]).transpose(0, 1)


def _pack(positions, lanes):
    """Map each native byte to its permanent lane, filling short lanes with -1."""
    lane = positions % lanes
    order = np.argsort(lane, kind="stable")
    counts = np.bincount(lane, minlength=lanes)
    row = np.arange(len(order)) - np.repeat(counts.cumsum() - counts, counts)
    indices = np.full((counts.max(), lanes), -1, dtype=np.int64)
    indices[row, lane[order]] = order
    return indices


def score(model, residual, support, device, block_batch=BLOCK_BATCH):
    """Bound intermediate windows by block_batch, return native-grid bits/byte."""
    import torch

    if type(block_batch) is not int or block_batch < 1:
        raise ValueError("MSDZip block batch must be a positive integer")
    tiles = byte_offsets(support)
    flat = residual.ravel()
    output = torch.full((flat.size,), float("nan"), device=device, dtype=torch.float32)
    forwards = processed = 0
    for start in range(0, len(tiles), block_batch):
        group = tiles[start:start + block_batch]
        rows, columns = np.nonzero(group >= 0)
        if not len(rows):
            continue
        positions = group[rows, columns]
        contexts = _contexts(flat, group, rows, columns, model.timesteps)
        indices = _pack(positions, model.batchsize)
        active = indices >= 0
        inputs = np.zeros((*indices.shape, model.timesteps), dtype=np.int64)
        inputs[active] = contexts[indices[active]]
        targets = np.full(indices.shape, -100, dtype=np.int64)
        targets[active] = flat[positions[indices[active]]]
        logits = predict_groups(model, torch.as_tensor(inputs, device=device))
        loss = torch.nn.functional.cross_entropy(
            logits.reshape(-1, 256), torch.as_tensor(targets.ravel(), device=device), reduction="none")
        # Index with integer vectors to avoid a device synchronization per batch.
        src = torch.as_tensor(np.flatnonzero(active), device=device)
        dest = torch.as_tensor(positions[indices[active]], device=device)
        output.index_copy_(0, dest, loss.index_select(0, src).float())
        forwards += 1
        processed += len(positions)
    raw = (output / math.log(2)).cpu().numpy().reshape(residual.shape).mean(axis=-1)
    if (processed != 3 * int(support.sum()) or not np.isfinite(raw[support]).all()
            or np.any(raw[support] < 0) or not np.isnan(raw[~support]).all()):
        raise ValueError("Invalid native MSDZip block map or coverage")
    return raw, dict(blocks=len(tiles), forwards=forwards, valid_bytes=processed,
                     padding_pixels=len(tiles) * SIDE * SIDE - support.size,
                     unsupported_pixels=support.size - processed // 3,
                     bits_per_valid_byte=float(raw[support].mean(dtype=np.float64)))
