#!/usr/bin/env python3
"""Export trained Stage 1+2 Hierarchical RL Policy (.pt) to compact C++17 binary (.rlp).

Zero PyTorch dependency on LicheeRV Nano! The exported .rlp file contains both
the Stage 2 Outer-Loop MLP (231->256->256->2) and Stage 1 Inner-Loop MLP
(90->128->128->4), plus exact observation normalization stats and mixer metadata.

Also writes a small golden parity vector file (`--parity-out`) so C++ tests can
verify exact numerical equivalence (<1e-5 max abs error) against PyTorch.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

import numpy as np
import torch

MAGIC = b"RLP1"
FORMAT_VERSION = 1


def _resolve_inner_path(outer_ckpt: dict, outer_path: Path) -> Path:
    raw = str(outer_ckpt.get("inner_ckpt", ""))
    p = Path(raw)
    if p.exists():
        return p
    # Handle /mnt/e/... vs E:\... cross-OS paths
    if raw.startswith("/mnt/") and len(raw) > 6:
        drive = raw[5].upper()
        win_p = Path(f"{drive}:/" + raw[7:])
        if win_p.exists():
            return win_p
    candidate = outer_path.parent.parent / p.parent.name / p.name
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Could not resolve inner_ckpt: {raw}")


def _extract_mlp_weights(ckpt: dict) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    mean = ckpt["actor_mean"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    var = ckpt["actor_var"].detach().cpu().numpy().astype(np.float32).reshape(-1)
    std = np.sqrt(var + 1e-8).astype(np.float32)

    pnet = ckpt["policy_net_state_dict"]
    anet = ckpt["action_net_state_dict"]
    tensors = [
        pnet["0.weight"].detach().cpu().numpy().astype(np.float32),
        pnet["0.bias"].detach().cpu().numpy().astype(np.float32),
        pnet["2.weight"].detach().cpu().numpy().astype(np.float32),
        pnet["2.bias"].detach().cpu().numpy().astype(np.float32),
        anet["weight"].detach().cpu().numpy().astype(np.float32),
        anet["bias"].detach().cpu().numpy().astype(np.float32),
    ]
    return mean, std, tensors


def _mlp_forward_np(x: np.ndarray, mean: np.ndarray, std: np.ndarray, tensors: list[np.ndarray]) -> np.ndarray:
    w0, b0, w1, b1, w2, b2 = tensors
    xn = np.clip((x.astype(np.float32) - mean) / std, -10.0, 10.0)
    h0 = np.tanh(w0 @ xn + b0)
    h1 = np.tanh(w1 @ h0 + b1)
    return np.clip(w2 @ h1 + b2, -1.0, 1.0)


def main() -> int:
    ap = argparse.ArgumentParser(description="Export hierarchical RL policy to .rlp binary for LicheeRV Nano")
    ap.add_argument(
        "--outer",
        default="runs/rl_models/outer_hier_20261220_185526/best_outer_loop.pt",
        help="Path to Stage 2 outer_loop .pt checkpoint",
    )
    ap.add_argument("--out", default="rl_vision/models/best_hier_v3.rlp", help="Output .rlp binary path")
    ap.add_argument("--parity-out", default="rl_vision/models/best_hier_v3_parity.bin", help="Golden parity binary")
    ap.add_argument("--servo-limit-deg", type=float, default=60.0, help="Servo angle limit in degrees")
    ap.add_argument("--cam-pitch-nom-deg", type=float, default=-5.0, help="Nominal camera pitch offset deg")
    ap.add_argument("--cam-yaw-nom-deg", type=float, default=0.0, help="Nominal camera yaw offset deg")
    ap.add_argument("--invert-180", type=int, default=1, help="1 if inverted launch rail (default 1)")
    args = ap.parse_args()

    outer_path = Path(args.outer).resolve()
    outer_ckpt = torch.load(str(outer_path), map_location="cpu")
    inner_path = _resolve_inner_path(outer_ckpt, outer_path)
    inner_ckpt = torch.load(str(inner_path), map_location="cpu")

    outer_fv = int(outer_ckpt.get("outer_feature_version", 3))
    outer_stack = int(outer_ckpt.get("obs_stack", 10))
    outer_frame_dim = 22
    outer_actor_dim = int(outer_ckpt["actor_dim"])
    outer_extra_dim = outer_actor_dim - outer_stack * outer_frame_dim
    outer_hidden = int(outer_ckpt.get("outer_hidden_dim", 256))
    mixer_version = int(outer_ckpt.get("mixer_version", 2))

    inner_stack = int(inner_ckpt.get("obs_stack", 6))
    inner_frame_dim = int(inner_ckpt.get("obs_frame_dim", 15))
    inner_actor_dim = int(inner_ckpt["actor_dim"])
    inner_hidden = int(inner_ckpt["policy_net_state_dict"]["0.bias"].shape[0])

    o_mean, o_std, o_tensors = _extract_mlp_weights(outer_ckpt)
    i_mean, i_std, i_tensors = _extract_mlp_weights(inner_ckpt)

    assert o_mean.shape == (outer_actor_dim,), (o_mean.shape, outer_actor_dim)
    assert i_mean.shape == (inner_actor_dim,), (i_mean.shape, inner_actor_dim)
    assert o_tensors[0].shape == (outer_hidden, outer_actor_dim)
    assert o_tensors[4].shape == (2, outer_hidden)
    assert i_tensors[0].shape == (inner_hidden, inner_actor_dim)
    assert i_tensors[4].shape == (4, inner_hidden)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Header: 4s + 13I + 3f = 4 + 52 + 12 = 68 bytes
    header = struct.pack(
        "<4s13I3f",
        MAGIC,
        FORMAT_VERSION,
        outer_fv,
        outer_stack,
        outer_frame_dim,
        outer_extra_dim,
        outer_actor_dim,
        outer_hidden,
        inner_stack,
        inner_frame_dim,
        inner_actor_dim,
        inner_hidden,
        mixer_version,
        int(args.invert_180 != 0),
        float(args.servo_limit_deg),
        float(args.cam_pitch_nom_deg),
        float(args.cam_yaw_nom_deg),
    )

    with out_path.open("wb") as f:
        f.write(header)
        f.write(o_mean.tobytes())
        f.write(o_std.tobytes())
        for t in o_tensors:
            f.write(np.ascontiguousarray(t, dtype=np.float32).tobytes())
        f.write(i_mean.tobytes())
        f.write(i_std.tobytes())
        for t in i_tensors:
            f.write(np.ascontiguousarray(t, dtype=np.float32).tobytes())

    # Generate golden parity test vectors (4 deterministic random inputs -> exact outputs)
    rng = np.random.default_rng(20261222)
    n_cases = 4
    parity_path = Path(args.parity_out)
    with parity_path.open("wb") as pf:
        pf.write(struct.pack("<3I", n_cases, outer_actor_dim, inner_actor_dim))
        for _ in range(n_cases):
            xo = rng.normal(0.0, 0.5, size=(outer_actor_dim,)).astype(np.float32)
            xi = rng.normal(0.0, 0.5, size=(inner_actor_dim,)).astype(np.float32)
            yo = _mlp_forward_np(xo, o_mean, o_std, o_tensors)
            yi = _mlp_forward_np(xi, i_mean, i_std, i_tensors)
            pf.write(xo.tobytes())
            pf.write(yo.tobytes())
            pf.write(xi.tobytes())
            pf.write(yi.tobytes())

    meta = dict(
        outer_ckpt=str(outer_path),
        inner_ckpt=str(inner_path),
        outer_feature_version=outer_fv,
        outer_obs_stack=outer_stack,
        outer_actor_dim=outer_actor_dim,
        outer_hidden_dim=outer_hidden,
        inner_obs_stack=inner_stack,
        inner_actor_dim=inner_actor_dim,
        inner_hidden_dim=inner_hidden,
        mixer_version=mixer_version,
        servo_limit_deg=args.servo_limit_deg,
        cam_pitch_nom_deg=args.cam_pitch_nom_deg,
        cam_yaw_nom_deg=args.cam_yaw_nom_deg,
        file_bytes=out_path.stat().st_size,
    )
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
