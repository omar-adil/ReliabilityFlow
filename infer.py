#!/usr/bin/env python3
"""
infer.py
========
Inference script: load a trained ReliabilityFlow checkpoint, run it on an
image pair, and save the flow, confidence, and post-processed outputs.

Usage
-----
python infer.py \\
    --checkpoint checkpoints/reliability_flow/checkpoint_best.pth \\
    --img1 path/to/frame1.png \\
    --img2 path/to/frame2.png \\
    --out_dir outputs/

Optional flags:
    --smooth         Apply confidence-guided smoothing
    --rejection_tau  Confidence threshold for pixel rejection (default 0.3)
    --iters          GRU iterations (default 20)
    --device         cuda | cpu
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))

from models.reliability_flow_net import ReliabilityFlow
from postprocessing.reliability_postprocessing import apply_reliability_postprocessing
from utils.flow_utils import (
    flow_to_rgb,
    confidence_to_rgb,
    normalize_image,
    pad_to_divisible,
    unpad,
)


def load_image(path: str) -> torch.Tensor:
    """Load image → (1, 3, H, W) float32 [0, 255]."""
    img = np.array(Image.open(path).convert("RGB"), dtype=np.float32)
    return torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint",    required=True)
    p.add_argument("--img1",          required=True)
    p.add_argument("--img2",          required=True)
    p.add_argument("--out_dir",       default="outputs")
    p.add_argument("--iters",         type=int,   default=20)
    p.add_argument("--smooth",        action="store_true")
    p.add_argument("--rejection_tau", type=float, default=0.3)
    p.add_argument("--device",        default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)

    # ---- Load checkpoint ----
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg_dict = ckpt.get("cfg", {})
    model_cfg = cfg_dict.get("model", {})

    model = ReliabilityFlow(
        feature_dim=    model_cfg.get("feature_dim",   256),
        hidden_dim=     model_cfg.get("hidden_dim",    128),
        context_dim=    model_cfg.get("context_dim",   128),
        corr_levels=    model_cfg.get("corr_levels",   4),
        corr_radius=    model_cfg.get("corr_radius",   4),
        iters=          args.iters,
        upsample=       model_cfg.get("upsample",      True),
        predict_failure=model_cfg.get("predict_failure", True),
    )
    # Strip the "_orig_mod." prefix present in checkpoints saved from a
    # torch.compile-wrapped model so they load into this plain module.
    state = {
        (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
        for k, v in ckpt["model"].items()
    }
    model.load_state_dict(state)
    model.to(device).eval()

    # ---- Load and pad images ----
    img1 = load_image(args.img1).to(device)
    img2 = load_image(args.img2).to(device)

    img1_n, pad1 = pad_to_divisible(normalize_image(img1), 8)
    img2_n, pad2 = pad_to_divisible(normalize_image(img2), 8)

    # ---- Predict ----
    with torch.no_grad():
        out = model.predict(img1_n, img2_n, iters=args.iters)

    flow_t, conf_t, log_var_t = out["flow"], out["conf"], out["log_var"]
    assert flow_t is not None and conf_t is not None and log_var_t is not None
    flow     = unpad(flow_t,    pad1)
    conf     = unpad(conf_t,    pad1)
    log_var  = unpad(log_var_t, pad1)
    fail_t   = out.get("fail_mask")
    fail     = unpad(fail_t, pad1) if fail_t is not None else None

    # ---- Post-processing ----
    if args.smooth:
        post = apply_reliability_postprocessing(
            flow, conf, img1,
            rejection_tau=args.rejection_tau,
        )
        flow_out = post["flow_smooth"]
        trust    = post["trust_mask"]
    else:
        flow_out = flow
        trust    = (conf.squeeze(1) > args.rejection_tau)

    # ---- Visualize & save ----
    flow_np  = flow_out[0].permute(1, 2, 0).cpu().numpy()
    conf_np  = conf[0, 0].cpu().numpy()
    trust_np = trust[0].cpu().numpy().astype(np.uint8) * 255

    flow_vis = flow_to_rgb(flow_np)
    conf_vis = confidence_to_rgb(conf_np)

    Image.fromarray(flow_vis).save(out_dir / "flow.png")
    Image.fromarray(conf_vis).save(out_dir / "confidence.png")
    Image.fromarray(trust_np).save(out_dir / "trust_mask.png")

    # Save raw flow as .npy
    np.save(out_dir / "flow.npy", flow_np)
    np.save(out_dir / "confidence.npy", conf_np)

    if fail is not None:
        fail_np = (fail[0, 0].cpu().numpy() * 255).astype(np.uint8)
        Image.fromarray(fail_np).save(out_dir / "fail_mask.png")

    print(f"Outputs saved to {out_dir}/")
    print(f"  Flow magnitude: mean={np.linalg.norm(flow_np, axis=-1).mean():.2f} px")
    print(f"  Mean confidence: {conf_np.mean():.4f}")
    trusted_frac = trust_np.mean() / 255
    print(f"  Trusted pixels: {trusted_frac:.1%}")


if __name__ == "__main__":
    main()
