"""
trainer.py
==========
Training loop for ReliabilityFlow with:
- Curriculum-staged training (synthetic → corruptions → real)
- Bidirectional forward-backward consistency during training
- Mixed-precision (torch.cuda.amp)
- Gradient clipping
- TensorBoard + optional W&B logging
- Checkpointing (latest + best EPE)
- Warm-starting from RAFT weights
"""

from __future__ import annotations

import os
import sys
import time
import logging
from pathlib import Path
from typing import Any, Optional, cast

import torch
import torch.nn as nn
import torch.optim as optim
from torch.amp.grad_scaler import GradScaler
from torch.amp.autocast_mode import autocast
from torch.utils.data import DataLoader
from torch.utils.tensorboard.writer import SummaryWriter

from models.reliability_flow_net import ReliabilityFlow
from losses.combined_loss import CombinedLoss, LossWeights
from datasets.flow_datasets import build_train_dataset
from datasets.corruption_suite import CorruptionPipeline
from evaluation.benchmark import ReliabilityBenchmark
from configs.config import TrainConfig, StageConfig
from utils.flow_utils import normalize_image

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def strip_compile_prefix(state_dict: dict) -> dict:
    """Remove the '_orig_mod.' prefix torch.compile adds to state_dict keys."""
    prefix = "_orig_mod."
    return {
        (k[len(prefix):] if k.startswith(prefix) else k): v
        for k, v in state_dict.items()
    }


def fetch_optimizer(
    model: nn.Module,
    cfg: TrainConfig,
    total_steps: int,
) -> tuple[optim.Optimizer, Any]:
    optimizer = optim.AdamW(
        model.parameters(),
        lr=cfg.optim.lr,
        weight_decay=cfg.optim.weight_decay,
        eps=cfg.optim.eps,
    )
    if cfg.optim.scheduler == "OneCycleLR":
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer,
            max_lr=cfg.optim.lr,
            total_steps=total_steps + 100,
            pct_start=cfg.optim.onecycle_pct_start,
        )
    elif cfg.optim.scheduler == "StepLR":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=cfg.optim.step_lr_step,
            gamma=cfg.optim.step_lr_gamma,
        )
    else:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    return optimizer, scheduler


def load_raft_weights(
    model: ReliabilityFlow,
    raft_ckpt_path: str,
    strict: bool = False,
) -> None:
    """
    Warm-start from a RAFT checkpoint.  Only loads keys that match the
    ReliabilityFlow architecture (feature encoder, context encoder, update block).
    The confidence head is always randomly initialized.
    """
    if not os.path.exists(raft_ckpt_path):
        logger.warning(f"RAFT checkpoint not found at {raft_ckpt_path}, skipping.")
        return

    raft_state = torch.load(raft_ckpt_path, map_location="cpu", weights_only=True)
    # Some RAFT checkpoints are wrapped in DataParallel
    if all(k.startswith("module.") for k in raft_state.keys()):
        raft_state = {k[7:]: v for k, v in raft_state.items()}

    model_state = model.state_dict()
    matched = {
        k: v for k, v in raft_state.items()
        if k in model_state and model_state[k].shape == v.shape
    }
    missing = [k for k in model_state if k not in matched]
    logger.info(f"Loaded {len(matched)} / {len(model_state)} keys from RAFT checkpoint.")
    if missing:
        logger.info(f"  Randomly initialized: {missing[:10]} {'...' if len(missing) > 10 else ''}")
    model.load_state_dict({**model_state, **matched}, strict=False)


# ---------------------------------------------------------------------------
# Corruption augmentor wrapper for DataLoader
# ---------------------------------------------------------------------------

class CorruptedBatchTransform:
    """Called on each CPU batch to apply corruption pipeline."""

    def __init__(self, stage: int) -> None:
        self.pipeline = CorruptionPipeline(corrupt_both=False)
        self.stage    = stage

    def __call__(self, batch: dict) -> dict:
        if self.stage == 0:
            return batch
        import numpy as np
        B = batch["img1"].shape[0]
        # ascontiguousarray: permute().numpy().astype(order='K') keeps permuted
        # strides, which cv2 in-place drawing (RainStreaks) rejects
        imgs1 = np.ascontiguousarray(batch["img1"].permute(0, 2, 3, 1).numpy().astype(np.uint8))
        imgs2 = np.ascontiguousarray(batch["img2"].permute(0, 2, 3, 1).numpy().astype(np.uint8))
        out1, out2 = [], []
        for i in range(B):
            i1, i2 = self.pipeline(imgs1[i], imgs2[i], stage=self.stage)
            out1.append(torch.from_numpy(i1).permute(2, 0, 1).float())
            out2.append(torch.from_numpy(i2).permute(2, 0, 1).float())
        batch["img1"] = torch.stack(out1)
        batch["img2"] = torch.stack(out2)
        return batch


# ---------------------------------------------------------------------------
# Main trainer
# ---------------------------------------------------------------------------

class Trainer:
    """
    Full training orchestrator.

    Usage
    -----
        cfg = TrainConfig()
        cfg.datasets.chairs_root = "/data/FlyingChairs"
        trainer = Trainer(cfg)
        trainer.train()
    """

    def __init__(
        self,
        cfg: TrainConfig,
        raft_init_path: Optional[str] = None,
        resume_path: Optional[str] = None,
    ) -> None:
        self.cfg = cfg
        torch.manual_seed(cfg.seed)

        # Device
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"Using device: {self.device}")

        # Let cuDNN auto-tune convolution algorithms for fixed-size inputs.
        # Gives ~5-10 % extra throughput with no accuracy impact.
        if self.device.type == "cuda":
            torch.backends.cudnn.benchmark = True

        # Model
        self.model = ReliabilityFlow(
            feature_dim=cfg.model.feature_dim,
            hidden_dim=cfg.model.hidden_dim,
            context_dim=cfg.model.context_dim,
            corr_levels=cfg.model.corr_levels,
            corr_radius=cfg.model.corr_radius,
            iters=cfg.model.iters_train,
            upsample=cfg.model.upsample,
            predict_failure=cfg.model.predict_failure,
        ).to(self.device)

        logger.info(f"Model parameters: {count_parameters(self.model):,}")

        if raft_init_path:
            load_raft_weights(self.model, raft_init_path)

        if cfg.compile_model and hasattr(torch, "compile"):
            # torch.compile returns an OptimizedModule that proxies the
            # original; cast keeps the ReliabilityFlow interface for typing.
            self.model = cast(ReliabilityFlow, torch.compile(self.model))

        # Loss
        lw = LossWeights(
            flow_reg=cfg.loss.flow_reg,
            nll=cfg.loss.nll,
            consistency=cfg.loss.consistency,
            occlusion_cls=cfg.loss.occlusion_cls,
            calibration=cfg.loss.calibration,
        )
        self.criterion = CombinedLoss(
            weights=lw,
            gamma=cfg.loss.gamma,
            max_flow=cfg.loss.max_flow,
        )

        # Mixed precision (only meaningful on CUDA)
        self.amp_enabled = cfg.mixed_precision and self.device.type == "cuda"
        self.scaler = GradScaler("cuda", enabled=self.amp_enabled)

        # Logging
        log_dir = Path(cfg.logging.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(log_dir))

        if cfg.logging.use_wandb:
            import wandb
            wandb.init(
                project=cfg.logging.wandb_project,
                entity=cfg.logging.wandb_entity,
                config=cfg.to_dict(),
            )

        self.ckpt_dir = Path(cfg.logging.checkpoint_dir)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

        # State
        self.global_step = 0
        self.best_epe    = float("inf")
        # Curriculum position (persisted in checkpoints so an interrupted run
        # resumes mid-curriculum instead of restarting from stage 1).
        self.stage_idx     = 0
        self.step_in_stage = 0
        # Optimizer/scheduler/scaler states loaded from a checkpoint, applied
        # once the stage's optimizer is re-created in _train_stage.
        self._pending_state: Optional[dict] = None
        # Live references so _save_checkpoint can persist their state.
        self._optimizer: Optional[optim.Optimizer] = None
        self._scheduler: Optional[Any] = None

        if resume_path:
            self._resume(resume_path)

    # ------------------------------------------------------------------
    # Training a single stage
    # ------------------------------------------------------------------

    def _train_stage(self, stage: StageConfig, start_step: int = 0) -> None:
        logger.info(
            f"\n{'='*60}\n"
            f"Stage: {stage.name} | steps={stage.total_steps} | "
            f"batch={stage.batch_size} | iters={stage.iters_train} | "
            f"corr={stage.corruption_stage}"
            + (f" | RESUMING at step {start_step}" if start_step else "")
            + f"\n{'='*60}"
        )

        # Dataset
        dataset = build_train_dataset(
            chairs_root=self.cfg.datasets.chairs_root,
            things_root=self.cfg.datasets.things_root,
            sintel_root=self.cfg.datasets.sintel_root,
            kitti_root=self.cfg.datasets.kitti_root,
            spring_root=self.cfg.datasets.spring_root,
            spring_flow_root=getattr(self.cfg.datasets, "spring_flow_root", None),
            hd1k_root=self.cfg.datasets.hd1k_root,
            crop_size=stage.crop_size,
            curriculum_stage=stage.corruption_stage,
            dataset_names=stage.dataset_names,
        )
        nw = self.cfg.datasets.num_workers
        dataloader = DataLoader(
            dataset,
            batch_size=stage.batch_size,
            shuffle=True,
            num_workers=nw,
            pin_memory=True,
            drop_last=True,
            # Keep workers alive across DataLoader iterations so they don't
            # restart each epoch — measurable speedup on Windows.
            persistent_workers=(nw > 0),
            # Each worker pre-loads 2 batches ahead of what the GPU needs.
            prefetch_factor=2 if nw > 0 else None,
        )

        # Optimizer + scheduler (re-created each stage)
        optimizer, scheduler = fetch_optimizer(self.model, self.cfg, stage.total_steps)
        self._optimizer, self._scheduler = optimizer, scheduler

        # Mid-stage resume: restore optimizer/scheduler/scaler state saved by
        # _save_checkpoint. OneCycleLR's state includes its step counter, so
        # the LR schedule continues where it stopped.
        if self._pending_state is not None:
            try:
                optimizer.load_state_dict(self._pending_state["optimizer"])
                scheduler.load_state_dict(self._pending_state["scheduler"])
                if self._pending_state.get("scaler"):
                    self.scaler.load_state_dict(self._pending_state["scaler"])
                logger.info("Restored optimizer/scheduler/scaler state from checkpoint")
            except Exception as e:  # state incompatible (e.g., config changed)
                logger.warning(f"Could not restore optimizer state ({e}); starting fresh")
            self._pending_state = None

        corruption_transform = CorruptedBatchTransform(stage=stage.corruption_stage)

        self.model.train()
        step_in_stage = start_step
        t_stage_start = time.time()
        t0 = time.time()

        while step_in_stage < stage.total_steps:
            for batch in dataloader:
                if step_in_stage >= stage.total_steps:
                    break

                # Apply corruption transform (CPU-side)
                batch = corruption_transform(batch)

                img1    = normalize_image(batch["img1"]).to(self.device)
                img2    = normalize_image(batch["img2"]).to(self.device)
                flow_gt = batch["flow"].to(self.device)
                valid   = batch["valid"].to(self.device)
                occ     = batch.get("occ_mask")
                if occ is not None:
                    occ = occ.to(self.device)

                optimizer.zero_grad(set_to_none=True)

                with autocast("cuda", enabled=self.amp_enabled):
                    fwd_out = self.model(img1, img2, iters=stage.iters_train)

                    bwd_out = None
                    if stage.use_consistency:
                        with torch.no_grad():
                            bwd_out = self.model(img2, img1, iters=6, test_mode=False)

                    loss, log_dict = self.criterion(
                        fwd_out=fwd_out,
                        flow_gt=flow_gt,
                        valid=valid,
                        bwd_out=bwd_out,
                        occ_label=occ,
                    )

                self.scaler.scale(loss).backward()
                self.scaler.unscale_(optimizer)
                grad_norm = nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.cfg.optim.clip_grad_norm
                )
                self.scaler.step(optimizer)
                self.scaler.update()
                scheduler.step()

                step_in_stage  += 1
                self.global_step += 1
                self.step_in_stage = step_in_stage

                # ---- Per-step terminal heartbeat (overwrites same line) ----
                elapsed_total = time.time() - t_stage_start
                steps_done    = max(step_in_stage - start_step, 1)
                sps           = steps_done / elapsed_total
                remaining_s   = (stage.total_steps - step_in_stage) / max(sps, 1e-6)
                h, rem        = divmod(int(remaining_s), 3600)
                m, s          = divmod(rem, 60)
                eta_str       = f"{h:02d}:{m:02d}:{s:02d}"
                pct           = 100.0 * step_in_stage / stage.total_steps
                bar_fill      = int(pct / 5)          # 20-char bar
                # ASCII bar: non-ASCII glyphs raise UnicodeEncodeError on
                # Windows consoles that default to cp1252.
                bar           = "#" * bar_fill + "." * (20 - bar_fill)
                mem_gb        = (torch.cuda.memory_reserved() / 1e9
                                 if self.device.type == "cuda" else 0.0)
                loss_val      = log_dict.get("loss/total", float("nan"))
                sys.stdout.write(
                    f"\r  [{bar}] {pct:5.1f}%  "
                    f"step {step_in_stage}/{stage.total_steps}  "
                    f"loss={loss_val:.4f}  "
                    f"mem={mem_gb:.1f}GB  "
                    f"ETA={eta_str}  "
                    f"{sps:.2f}it/s"
                )
                sys.stdout.flush()

                # ---- Detailed log every N steps ----
                if self.global_step % self.cfg.logging.log_every == 0:
                    elapsed_window = time.time() - t0
                    lr = optimizer.param_groups[0]["lr"]
                    log_dict["lr"]             = lr
                    log_dict["grad_norm"]      = float(grad_norm)
                    log_dict["gpu_mem_gb"]     = mem_gb
                    log_dict["steps_per_sec"]  = self.cfg.logging.log_every / max(elapsed_window, 1e-6)
                    for k, v in log_dict.items():
                        self.writer.add_scalar(f"train/{k}", v, self.global_step)

                    # Print on a fresh line so the progress bar is not clobbered
                    sys.stdout.write("\n")
                    sys.stdout.flush()

                    # Build optional loss-component string
                    extra = ""
                    for key in ("loss/consistency", "loss/occ_cls", "loss/calibration"):
                        if key in log_dict:
                            short = key.split("/")[1][:4]
                            extra += f" | {short}={log_dict[key]:.4f}"

                    logger.info(
                        f"[{stage.name}] "
                        f"step={self.global_step:07d} ({step_in_stage}/{stage.total_steps})  "
                        f"loss={log_dict['loss/total']:.4f}  "
                        f"reg={log_dict['loss/flow_reg']:.4f}  "
                        f"nll={log_dict['loss/nll']:.4f}"
                        f"{extra}  "
                        f"gnorm={float(grad_norm):.2f}  "
                        f"lr={lr:.2e}  "
                        f"mem={mem_gb:.1f}GB  "
                        f"{log_dict['steps_per_sec']:.2f}it/s  "
                        f"ETA={eta_str}"
                    )
                    t0 = time.time()

                # ---- Evaluation ----
                if self.global_step % self.cfg.logging.eval_every == 0:
                    self._run_eval()

                # ---- Checkpoint ----
                if self.global_step % self.cfg.logging.save_every == 0:
                    self._save_checkpoint("latest")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _run_eval(self) -> None:
        if self.cfg.datasets.sintel_root is None:
            return

        self.model.eval()
        bench = ReliabilityBenchmark(
            self.model, device=str(self.device), batch_size=4,
            results_dir=str(Path(self.cfg.logging.log_dir) / "eval_results"),
            tag=f"step{self.global_step:07d}",
        )

        results = bench.run_sintel(self.cfg.datasets.sintel_root, passes=("clean",))
        if "sintel_clean" not in results:
            logger.warning("Eval produced no sintel_clean result; skipping")
            self.model.train()
            return
        r = results["sintel_clean"]
        epe_clean = r.epe

        for name, val in (("EPE", r.epe), ("Fl", r.fl_all), ("ECE", r.ece),
                          ("MCE", r.mce), ("AUSE", r.ause), ("AURC", r.aurc),
                          ("FailAUROC", r.failure_auroc)):
            if val == val:  # skip NaN
                self.writer.add_scalar(f"eval/sintel_clean_{name}", val, self.global_step)

        # Append one JSON line per evaluation — a machine-readable history of
        # every metric at every eval step (full provenance).
        hist_path = Path(self.cfg.logging.log_dir) / "eval_results" / "history.jsonl"
        hist_path.parent.mkdir(parents=True, exist_ok=True)
        import json as _json
        with open(hist_path, "a") as f:
            f.write(_json.dumps({"step": self.global_step, **r.to_dict()}) + "\n")

        if self.cfg.logging.use_wandb:
            import wandb
            wandb.log({"eval/EPE": r.epe, "eval/ECE": r.ece}, step=self.global_step)

        if epe_clean < self.best_epe:
            self.best_epe = epe_clean
            self._save_checkpoint("best")
            logger.info(f"  [best] New best EPE={epe_clean:.4f}")

        self.model.train()

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def train(self) -> None:
        logger.info(f"Starting ReliabilityFlow training from step {self.global_step}")
        for i, stage in enumerate(self.cfg.curriculum.stages):
            if i < self.stage_idx:
                logger.info(f"Skipping completed stage {i + 1}: {stage.name}")
                continue
            start = self.step_in_stage if i == self.stage_idx else 0
            if start >= stage.total_steps:
                # Stage already complete: its optimizer/scheduler state must
                # not leak into the next stage's fresh optimizer.
                self._pending_state = None
                self.stage_idx, self.step_in_stage = i + 1, 0
                continue
            self.stage_idx = i
            self._train_stage(stage, start_step=start)
            self.stage_idx, self.step_in_stage = i + 1, 0
        self._save_checkpoint("final")
        logger.info("Training complete.")

    # ------------------------------------------------------------------
    # Checkpoint I/O
    # ------------------------------------------------------------------

    def _save_checkpoint(self, tag: str) -> None:
        path = self.ckpt_dir / f"checkpoint_{tag}.pth"
        # If the model was wrapped by torch.compile, save the underlying
        # module's state_dict so keys are not "_orig_mod."-prefixed and the
        # checkpoint loads into an uncompiled ReliabilityFlow (infer.py,
        # --eval_only) without key mismatches.
        model_to_save = getattr(self.model, "_orig_mod", self.model)
        ckpt = {
            "global_step":   self.global_step,
            "model":         model_to_save.state_dict(),
            "best_epe":      self.best_epe,
            "cfg":           self.cfg.to_dict(),
            "stage_idx":     self.stage_idx,
            "step_in_stage": self.step_in_stage,
        }
        # Optimizer/scheduler/scaler state enable exact mid-stage resume.
        if self._optimizer is not None:
            ckpt["optimizer"] = self._optimizer.state_dict()
        if self._scheduler is not None:
            ckpt["scheduler"] = self._scheduler.state_dict()
        if self.scaler is not None:
            ckpt["scaler"] = self.scaler.state_dict()
        torch.save(ckpt, path)
        logger.info(f"Checkpoint saved: {path}")

    def _resume(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        state = strip_compile_prefix(ckpt["model"])
        model_to_load = getattr(self.model, "_orig_mod", self.model)
        model_to_load.load_state_dict(state)
        self.global_step   = ckpt.get("global_step", 0)
        self.best_epe      = ckpt.get("best_epe", float("inf"))
        self.stage_idx     = ckpt.get("stage_idx", 0)
        self.step_in_stage = ckpt.get("step_in_stage", 0)
        if "optimizer" in ckpt:
            self._pending_state = {
                "optimizer": ckpt["optimizer"],
                "scheduler": ckpt.get("scheduler"),
                "scaler":    ckpt.get("scaler"),
            }
        logger.info(
            f"Resumed from {path} at step {self.global_step} "
            f"(stage {self.stage_idx + 1}, step-in-stage {self.step_in_stage})"
        )
