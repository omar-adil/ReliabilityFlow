#!/usr/bin/env python3
"""
train.py
========
Entry point for ReliabilityFlow training.

Usage examples
--------------
# Train from scratch with default curriculum:
python train.py \\
    --chairs_root /data/FlyingChairs \\
    --things_root /data/FlyingThings3D \\
    --sintel_root /data/MPI-Sintel \\
    --kitti_root  /data/KITTI2015 \\
    --log_dir     runs/reliability_flow \\
    --ckpt_dir    checkpoints/reliability_flow

# Warm-start from RAFT:
python train.py --raft_init checkpoints/raft-sintel.pth ...

# Resume training:
python train.py --resume checkpoints/reliability_flow/checkpoint_latest.pth ...

# Run benchmark only (no training):
python train.py --eval_only --resume checkpoints/reliability_flow/checkpoint_best.pth ...
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import torch

# Make project root importable regardless of working directory
sys.path.insert(0, str(Path(__file__).parent))

from configs.config import TrainConfig
from training.trainer import Trainer, strip_compile_prefix
from evaluation.benchmark import ReliabilityBenchmark

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="ReliabilityFlow Training")

    # Dataset roots
    ds = p.add_argument_group("Datasets")
    ds.add_argument("--chairs_root", type=str, default=None)
    ds.add_argument("--things_root", type=str, default=None)
    ds.add_argument("--sintel_root", type=str, default=None)
    ds.add_argument("--kitti_root",  type=str, default=None)
    ds.add_argument("--spring_root", type=str, default=None)
    ds.add_argument("--spring_flow_root", type=str, default=None,
                    help="Separate Spring flow root (split download layout)")
    ds.add_argument("--hd1k_root",   type=str, default=None)
    ds.add_argument("--num_workers", type=int, default=8)

    # Model
    m = p.add_argument_group("Model")
    m.add_argument("--feature_dim",  type=int,   default=256)
    m.add_argument("--hidden_dim",   type=int,   default=128)
    m.add_argument("--context_dim",  type=int,   default=128)
    m.add_argument("--corr_levels",  type=int,   default=4)
    m.add_argument("--corr_radius",  type=int,   default=4)
    m.add_argument("--iters_train",  type=int,   default=12)
    m.add_argument("--iters_eval",   type=int,   default=20)
    m.add_argument("--no_upsample",  action="store_true")
    m.add_argument("--no_failure",   action="store_true", help="Disable failure-mask head")

    # Loss
    lo = p.add_argument_group("Loss")
    lo.add_argument("--w_flow",  type=float, default=1.0)
    lo.add_argument("--w_nll",   type=float, default=0.5)
    lo.add_argument("--w_cons",  type=float, default=0.1)
    lo.add_argument("--w_occ",   type=float, default=0.1)
    lo.add_argument("--w_calib", type=float, default=0.05)
    lo.add_argument("--gamma",   type=float, default=0.8)

    # Optimizer
    op = p.add_argument_group("Optimizer")
    op.add_argument("--lr",          type=float, default=2.5e-4)
    op.add_argument("--weight_decay", type=float, default=1e-4)
    op.add_argument("--clip_grad",   type=float, default=1.0)
    op.add_argument("--scheduler",   type=str,   default="OneCycleLR",
                    choices=["OneCycleLR", "StepLR", "CosineAnnealingLR"])

    # Training control
    tr = p.add_argument_group("Training")
    tr.add_argument("--seed",        type=int,  default=1234)
    tr.add_argument("--no_amp",      action="store_true", help="Disable mixed precision")
    tr.add_argument("--compile",     action="store_true", help="torch.compile (PyTorch >= 2)")
    tr.add_argument("--raft_init",   type=str,  default=None, help="Path to RAFT checkpoint")
    tr.add_argument("--resume",      type=str,  default=None, help="Resume from checkpoint")
    tr.add_argument("--config",      type=str,  default=None, help="Load full config JSON")
    tr.add_argument("--eval_only",   action="store_true")

    # Logging
    lg = p.add_argument_group("Logging")
    lg.add_argument("--log_dir",   type=str, default="runs/reliability_flow")
    lg.add_argument("--ckpt_dir",  type=str, default="checkpoints/reliability_flow")
    lg.add_argument("--log_every", type=int, default=100)
    lg.add_argument("--eval_every",type=int, default=5_000)
    lg.add_argument("--save_every",type=int, default=10_000)
    lg.add_argument("--wandb",     action="store_true")
    lg.add_argument("--wandb_project", type=str, default="reliability-flow")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Build config from args
# ---------------------------------------------------------------------------

def build_config(args: argparse.Namespace) -> TrainConfig:
    if args.config:
        cfg = TrainConfig.from_file(args.config)
    else:
        cfg = TrainConfig()

    # Override with CLI args
    cfg.model.feature_dim    = args.feature_dim
    cfg.model.hidden_dim     = args.hidden_dim
    cfg.model.context_dim    = args.context_dim
    cfg.model.corr_levels    = args.corr_levels
    cfg.model.corr_radius    = args.corr_radius
    cfg.model.iters_train    = args.iters_train
    cfg.model.iters_eval     = args.iters_eval
    cfg.model.upsample       = not args.no_upsample
    cfg.model.predict_failure = not args.no_failure

    cfg.loss.flow_reg   = args.w_flow
    cfg.loss.nll        = args.w_nll
    cfg.loss.consistency = args.w_cons
    cfg.loss.occlusion_cls = args.w_occ
    cfg.loss.calibration = args.w_calib
    cfg.loss.gamma = args.gamma

    cfg.optim.lr            = args.lr
    cfg.optim.weight_decay  = args.weight_decay
    cfg.optim.clip_grad_norm = args.clip_grad
    cfg.optim.scheduler     = args.scheduler

    # Only override dataset paths when explicitly provided on the CLI;
    # otherwise keep the defaults already baked into TrainConfig.
    if args.chairs_root is not None:
        cfg.datasets.chairs_root = args.chairs_root
    if args.things_root is not None:
        cfg.datasets.things_root = args.things_root
    if args.sintel_root is not None:
        cfg.datasets.sintel_root = args.sintel_root
    if args.kitti_root is not None:
        cfg.datasets.kitti_root  = args.kitti_root
    if args.spring_root is not None:
        cfg.datasets.spring_root = args.spring_root
    if args.spring_flow_root is not None:
        cfg.datasets.spring_flow_root = args.spring_flow_root
    if args.hd1k_root is not None:
        cfg.datasets.hd1k_root   = args.hd1k_root
    cfg.datasets.num_workers = args.num_workers

    cfg.logging.log_dir        = args.log_dir
    cfg.logging.checkpoint_dir = args.ckpt_dir
    cfg.logging.log_every      = args.log_every
    cfg.logging.eval_every     = args.eval_every
    cfg.logging.save_every     = args.save_every
    cfg.logging.use_wandb      = args.wandb
    cfg.logging.wandb_project  = args.wandb_project

    cfg.seed             = args.seed
    cfg.mixed_precision  = not args.no_amp
    cfg.compile_model    = args.compile

    return cfg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    logger.info(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")

    cfg = build_config(args)
    cfg.save(os.path.join(args.ckpt_dir, "config.json"))

    # ---- Eval-only mode ----
    if args.eval_only:
        if not args.resume:
            raise ValueError("--eval_only requires --resume <checkpoint_path>")
        from models.reliability_flow_net import ReliabilityFlow
        model = ReliabilityFlow(
            feature_dim=cfg.model.feature_dim,
            hidden_dim=cfg.model.hidden_dim,
            context_dim=cfg.model.context_dim,
            corr_levels=cfg.model.corr_levels,
            corr_radius=cfg.model.corr_radius,
            iters=cfg.model.iters_eval,
            upsample=cfg.model.upsample,
            predict_failure=cfg.model.predict_failure,
        )
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=True)
        model.load_state_dict(strip_compile_prefix(ckpt["model"]))
        device = "cuda" if torch.cuda.is_available() else "cpu"
        bench = ReliabilityBenchmark(
            model, device=device, iters=cfg.model.iters_eval,
            results_dir=os.path.join(args.log_dir, "final_results"), tag="evalonly",
        )
        if args.sintel_root:
            bench.run_sintel(args.sintel_root)
        if args.kitti_root:
            bench.run_kitti(args.kitti_root)
        if args.sintel_root:
            bench.run_corruption_benchmark(args.sintel_root)
        return

    # ---- Normal training ----
    trainer = Trainer(
        cfg,
        raft_init_path=args.raft_init,
        resume_path=args.resume,
    )
    trainer.train()

    # Final evaluation — persists the complete metric set and curve data
    # (JSON + NPZ) for later analysis.
    logger.info("Running final benchmark evaluation...")
    bench = ReliabilityBenchmark(
        trainer.model,
        device="cuda" if torch.cuda.is_available() else "cpu",
        iters=cfg.model.iters_eval,
        results_dir=os.path.join(args.log_dir, "final_results"),
        tag="final",
    )
    sintel_root = args.sintel_root or cfg.datasets.sintel_root
    kitti_root  = args.kitti_root  or cfg.datasets.kitti_root
    if sintel_root:
        bench.run_sintel(sintel_root)
    if kitti_root:
        bench.run_kitti(kitti_root)
    if sintel_root:
        logger.info("Running corruption robustness benchmark (10 types x 5 severities)...")
        bench.run_corruption_benchmark(sintel_root)


if __name__ == "__main__":
    main()
