"""Read MaskCLIP projections and LPOSS/GLA DINO weights with restricted torch.load."""
from __future__ import annotations

import inspect
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np


def load(torch, source):
    # Only the old torch.load signature forwards weights_only to the pickle
    # reader. Ordinary forwarding wrappers accept the restricted call directly.
    parameters = inspect.signature(torch.load).parameters
    if "weights_only" in parameters or "pickle_load_args" not in parameters:
        return torch.load(source, map_location="cpu", weights_only=True)

    # The lposs worker has PyTorch 1.12. Keep deserialization in the DINO
    # environment and pass back numeric arrays and plain metadata only.
    worker = Path(sys.prefix).parent / "scd_bench/bin/python"
    if not worker.is_file():
        worker = Path.home() / "miniconda3/envs/scd_bench/bin/python"
    if not worker.is_file():
        raise RuntimeError(f"Для чтения весов в старом PyTorch нужен Python scd_bench · {worker}")
    return _read_via_worker(torch, source, worker)


def _read_via_worker(torch, source, worker):
    snapshot = isinstance(source, io.BytesIO)
    with tempfile.TemporaryDirectory() as folder:
        archive = Path(folder) / "2026-12-29-clip-weights.npz"
        cmd = [worker, "-s", "-B", __file__, "-" if snapshot else source, archive]
        subprocess.run(cmd, input=source.getvalue() if snapshot else None, check=True, stdout=sys.stderr)
        with np.load(archive, allow_pickle=False) as data:
            if not snapshot:
                return {key: torch.from_numpy(data[key]) for key in data.files}
            result = json.loads(data["metadata"].item())
            result["head_state_dict"] = {"weight": torch.from_numpy(data["weight"])}
            block = {k[6:]: torch.from_numpy(data[k]) for k in data.files if k.startswith("block.")}
            if block:
                result["last_block_state_dict"] = block
            return result


if __name__ == "__main__":
    import torch

    path, target = sys.argv[1:]
    # Use the exact bytes already checked against the training record.
    stream = io.BytesIO(sys.stdin.buffer.read()) if path == "-" else path
    saved = torch.load(stream, map_location="cpu", weights_only=True)
    if path == "-":
        head = saved.pop("head_state_dict")
        if (saved.get("kind") != "maskclip_semantic" or set(head) != {"weight"}
                or saved.get("lora_state_dict") != {} or "adapter_state_dict" in saved):
            raise ValueError("Expected a MaskCLIP projection checkpoint")
        saved.pop("optimizer_state_dict", None)
        block = saved.pop("last_block_state_dict", {})
        depth1 = saved["config"]["architecture"]["head"] == "maskclip_ft_depth1"
        if not isinstance(block, dict) or depth1 != bool(block):
            raise ValueError("MaskCLIP depth does not match checkpoint tensors")
        arrays = {f"block.{key}": tensor.detach().numpy() for key, tensor in block.items()}
        np.savez(target, weight=head["weight"].detach().numpy(), metadata=json.dumps(saved), **arrays)
    else:
        state = saved.get("teacher", saved)
        np.savez(target, **{key: tensor.detach().numpy() for key, tensor in state.items()})
