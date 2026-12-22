"""Export Stage 1 Inner-Loop Overload Controller (best_inner_loop.pt) to a pure-C header for STM32.

Works both with PyTorch installed AND in pure Python + NumPy (reads PyTorch ZIP checkpoints directly).

Usage:
    python tools/export_stm32_inner_loop.py \
        --ckpt runs/rl_models/inner_overload_flow_v2_20261220_1524/best_inner_loop.pt \
        --out  stm32_handover_pack/stm32_src/inner_loop_weights.h
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import io
from pathlib import Path
import pickle
import zipfile
import numpy as np


def _load_pt_without_torch(ckpt_path: Path) -> dict:
    """Pure-Python + NumPy loader for standard PyTorch ZIP checkpoints (CPU float32/float64 tensors)."""
    DTYPE_MAP = {
        "FloatStorage": np.float32,
        "DoubleStorage": np.float64,
        "HalfStorage": np.float16,
        "IntStorage": np.int32,
        "LongStorage": np.int64,
        "ShortStorage": np.int16,
        "ByteStorage": np.uint8,
        "BoolStorage": np.bool_,
    }

    with zipfile.ZipFile(ckpt_path, "r") as zf:
        names = zf.namelist()
        pkl_name = next(n for n in names if n.endswith("data.pkl"))
        prefix = pkl_name[: -len("data.pkl")]

        class _StorageType:
            def __init__(self, dtype):
                self.dtype = dtype

        def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
            arr = storage
            if size == ():
                return np.array(arr[storage_offset])
            n_elems = int(np.prod(size))
            sub = arr[storage_offset : storage_offset + n_elems]
            return np.lib.stride_tricks.as_strided(
                sub,
                shape=size,
                strides=tuple(s * arr.itemsize for s in stride),
            ).copy()

        class _Unpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if module == "collections" and name == "OrderedDict":
                    return OrderedDict
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return _rebuild_tensor_v2
                if module == "torch" and name in DTYPE_MAP:
                    return _StorageType(DTYPE_MAP[name])
                return super().find_class(module, name)

            def persistent_load(self, pid):
                # pid = ('storage', StorageType, key, location, numel)
                _, stype, key, _loc, numel = pid
                raw = zf.read(f"{prefix}data/{key}")
                return np.frombuffer(raw, dtype=stype.dtype, count=int(numel)).copy()

        data = _Unpickler(io.BytesIO(zf.read(pkl_name))).load()
        return data


def _load_ckpt(ckpt_path: Path) -> dict:
    try:
        import torch  # type: ignore
        return torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    except ImportError:
        return _load_pt_without_torch(ckpt_path)


def _to_f32(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=np.float32)


def _format_c_array_1d(name: str, arr: np.ndarray, cols: int = 8) -> str:
    flat = np.asarray(arr, dtype=np.float32).reshape(-1)
    lines = [f"static const float {name}[{flat.size}] = {{"]
    for i in range(0, flat.size, cols):
        chunk = ", ".join(f"{float(v):.8e}f" for v in flat[i : i + cols])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def _format_c_array_2d(name: str, arr: np.ndarray, cols: int = 8) -> str:
    a = np.asarray(arr, dtype=np.float32)
    rows, ncols = a.shape
    lines = [f"static const float {name}[{rows}][{ncols}] = {{"]
    for r in range(rows):
        lines.append("    {")
        for c in range(0, ncols, cols):
            chunk = ", ".join(f"{float(v):.8e}f" for v in a[r, c : c + cols])
            lines.append(f"        {chunk},")
        lines.append("    },")
    lines.append("};")
    return "\n".join(lines)


def export_checkpoint(ckpt_path: Path, out_path: Path) -> None:
    ckpt = _load_ckpt(ckpt_path)

    obs_stack = int(ckpt["obs_stack"])
    obs_frame_dim = int(ckpt["obs_frame_dim"])
    actor_dim = int(ckpt["actor_dim"])
    cmd_accel_max = float(ckpt.get("cmd_accel_max", 6.0))

    actor_mean = _to_f32(ckpt["actor_mean"])
    actor_var = _to_f32(ckpt["actor_var"])
    actor_inv_std = (1.0 / np.sqrt(actor_var + 1e-8)).astype(np.float32)

    p_sd = ckpt["policy_net_state_dict"]
    a_sd = ckpt["action_net_state_dict"]

    fc1_w = _to_f32(p_sd["0.weight"])
    fc1_b = _to_f32(p_sd["0.bias"])
    fc2_w = _to_f32(p_sd["2.weight"])
    fc2_b = _to_f32(p_sd["2.bias"])
    act_w = _to_f32(a_sd["weight"])
    act_b = _to_f32(a_sd["bias"])

    hidden_dim = int(fc1_w.shape[0])
    action_dim = int(act_w.shape[0])

    assert actor_mean.shape == (actor_dim,)
    assert fc1_w.shape == (hidden_dim, actor_dim)
    assert fc2_w.shape == (hidden_dim, hidden_dim)
    assert act_w.shape == (action_dim, hidden_dim)

    header = f"""/* Auto-generated by tools/export_stm32_inner_loop.py
 * Source checkpoint: {ckpt_path.name}
 * Architecture: MLP {actor_dim} -> {hidden_dim} (Tanh) -> {hidden_dim} (Tanh) -> {action_dim} (Clamp [-1, 1])
 * obs_stack={obs_stack}, obs_frame_dim={obs_frame_dim}, cmd_accel_max={cmd_accel_max} m/s^2
 */
#ifndef STM32_INNER_LOOP_WEIGHTS_H
#define STM32_INNER_LOOP_WEIGHTS_H

#define INNER_OBS_STACK      {obs_stack}
#define INNER_OBS_FRAME_DIM  {obs_frame_dim}
#define INNER_ACTOR_DIM      {actor_dim}
#define INNER_HIDDEN_DIM     {hidden_dim}
#define INNER_ACTION_DIM     {action_dim}
#define INNER_CMD_ACCEL_MAX  {cmd_accel_max:.6f}f

{_format_c_array_1d("INNER_ACTOR_MEAN", actor_mean)}

{_format_c_array_1d("INNER_ACTOR_INV_STD", actor_inv_std)}

{_format_c_array_2d("INNER_FC1_W", fc1_w)}

{_format_c_array_1d("INNER_FC1_B", fc1_b)}

{_format_c_array_2d("INNER_FC2_W", fc2_w)}

{_format_c_array_1d("INNER_FC2_B", fc2_b)}

{_format_c_array_2d("INNER_ACT_W", act_w)}

{_format_c_array_1d("INNER_ACT_B", act_b)}

#endif /* STM32_INNER_LOOP_WEIGHTS_H */
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(header, encoding="utf-8")
    total_floats = (
        actor_mean.size + actor_inv_std.size
        + fc1_w.size + fc1_b.size
        + fc2_w.size + fc2_b.size
        + act_w.size + act_b.size
    )
    print(
        f"Exported {out_path} | obs={obs_stack}x{obs_frame_dim}={actor_dim}, "
        f"hidden={hidden_dim}, act={action_dim}, cmd_accel_max={cmd_accel_max} | "
        f"{total_floats:,} floats (~{total_floats * 4 / 1024:.1f} KB Flash)"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Export inner-loop .pt checkpoint to STM32 C header")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("runs/rl_models/inner_overload_flow_v2_20261220_1524/best_inner_loop.pt"),
        help="Path to best_inner_loop.pt",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("stm32_handover_pack/stm32_src/inner_loop_weights.h"),
        help="Output C header path",
    )
    args = parser.parse_args()
    export_checkpoint(args.ckpt, args.out)


if __name__ == "__main__":
    main()
