"""
configs/config.py
=================
Serialisable configuration dataclasses for ReliabilityFlow.

Field names match exactly what train.py and trainer.py reference.
"""

from __future__ import annotations
from rf_paths import P, DATA_ROOT  # local paths, see README

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

@dataclass
class ModelConfig:
    feature_dim: int      = 256
    hidden_dim: int       = 128
    context_dim: int      = 128
    corr_levels: int      = 4
    corr_radius: int      = 4
    iters_train: int      = 12
    iters_eval: int       = 20
    upsample: bool        = True
    predict_failure: bool = True   # enables the confidence / failure-mask head

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ModelConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------

@dataclass
class LossConfig:
    flow_reg:      float = 1.0    # weight for robust flow regression loss
    nll:           float = 0.5    # weight for NLL confidence loss
    consistency:   float = 0.1    # weight for bidirectional consistency loss
    occlusion_cls: float = 0.1    # weight for occlusion classification loss
    calibration:   float = 0.05   # weight for calibration loss
    gamma:         float = 0.8    # exponential decay across recurrent sequence
    max_flow:      float = 400.0  # ignore GT flow vectors larger than this (px)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LossConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# Optimiser
# ---------------------------------------------------------------------------

@dataclass
class OptimConfig:
    lr:                 float = 2.5e-4
    weight_decay:       float = 1e-4
    eps:                float = 1e-8
    clip_grad_norm:     float = 1.0
    scheduler:          str   = "OneCycleLR"
    onecycle_pct_start: float = 0.3
    step_lr_step:       int   = 50_000
    step_lr_gamma:      float = 0.5

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "OptimConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# Curriculum stages
# ---------------------------------------------------------------------------

@dataclass
class StageConfig:
    name:             str
    dataset_names:    List[str]
    total_steps:      int
    crop_size:        tuple = (368, 496)
    batch_size:       int   = 8
    corruption_stage: int   = 0    # 0=clean, 1=mild, 2=medium, 3=heavy
    use_consistency:  bool  = True
    # Number of recurrent GRU iterations during training.
    # Fewer iterations = faster training; more = better accuracy.
    # Stage 1 (pretraining) can use 6 — the model learns coarse motion.
    # Later fine-tuning stages benefit from 12 for sharper predictions.
    iters_train:      int   = 12

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["crop_size"] = list(self.crop_size)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "StageConfig":
        d2 = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        if "crop_size" in d2:
            d2["crop_size"] = tuple(d2["crop_size"])
        return cls(**d2)


@dataclass
class CurriculumConfig:
    stages: List[StageConfig] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.stages:
            self.stages = self._default_curriculum()

    @staticmethod
    def _default_curriculum() -> List[StageConfig]:
        # Full curriculum incl. FlyingThings3D (stage 2). Requires things_root
        # to be set (e.g. --things_root); stages only build the
        # datasets whose roots exist, but a stage whose only dataset is missing
        # will fail fast in build_train_dataset.
        return [
            StageConfig(
                name="chairs_pretrain",
                dataset_names=["FlyingChairs"],
                total_steps=100_000,
                crop_size=(368, 496),
                batch_size=8,
                corruption_stage=0,
                use_consistency=False,
                iters_train=6,      # 6 iters is enough for coarse pretraining; ~2x faster
            ),
            StageConfig(
                name="things_finetune",
                dataset_names=["FlyingThings3D"],
                total_steps=60_000,
                crop_size=(400, 720),
                batch_size=6,
                corruption_stage=0,
                use_consistency=False,
                iters_train=8,
            ),
            StageConfig(
                name="sintel_kitti",
                dataset_names=["MpiSintel", "KITTI2015"],
                total_steps=60_000,
                crop_size=(400, 720),
                batch_size=6,
                corruption_stage=1,
                use_consistency=True,
                iters_train=8,      # ramp up for real-data fine-tuning
            ),
            StageConfig(
                name="mixed_corruption",
                dataset_names=["FlyingChairs", "FlyingThings3D", "MpiSintel", "KITTI2015"],
                total_steps=40_000,
                crop_size=(368, 496),
                batch_size=6,
                corruption_stage=2,
                use_consistency=True,
                iters_train=10,
            ),
            StageConfig(
                name="sintel_kitti_finetune",
                dataset_names=["MpiSintel", "KITTI2015"],
                total_steps=20_000,
                crop_size=(400, 720),
                batch_size=6,
                corruption_stage=3,
                use_consistency=True,
                iters_train=12,     # full precision for final fine-tuning
            ),
        ]

    def to_dict(self) -> Dict[str, Any]:
        return {"stages": [s.to_dict() for s in self.stages]}

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "CurriculumConfig":
        stages = [StageConfig.from_dict(s) for s in d.get("stages", [])]
        return cls(stages=stages)


# ---------------------------------------------------------------------------
# Datasets  — accessed as cfg.datasets.*
# ---------------------------------------------------------------------------

@dataclass
class DatasetConfig:
    # Paths verified against $RF_DATA on 2026-04-05
    chairs_root:      Optional[str] = P(DATA_ROOT, "FlyingChairs")
    things_root:      Optional[str] = None   # optical_flow not yet downloaded — see README
    sintel_root:      Optional[str] = P(DATA_ROOT, "MPI-Sintel-complete")
    kitti_root:       Optional[str] = P(DATA_ROOT, "data_scene_flow")
    spring_root:      Optional[str] = P(DATA_ROOT, "train_frame_left", "spring")
    spring_flow_root: Optional[str] = P(DATA_ROOT, "train_flow_FW_left", "spring")
    hd1k_root:        Optional[str] = None

    num_workers: int = 4   # safe on a laptop; raise to 8 on a GPU workstation

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "DatasetConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# Logging — accessed as cfg.logging.*
# ---------------------------------------------------------------------------

@dataclass
class LoggingConfig:
    log_dir:        str           = "runs/reliability_flow"
    checkpoint_dir: str           = "checkpoints/reliability_flow"
    log_every:      int           = 10
    eval_every:     int           = 5_000
    save_every:     int           = 10_000
    use_wandb:      bool          = False
    wandb_project:  str           = "reliability-flow"
    wandb_entity:   Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LoggingConfig":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


# ---------------------------------------------------------------------------
# Top-level config — accessed as cfg.*
# ---------------------------------------------------------------------------

@dataclass
class TrainConfig:
    model:      ModelConfig      = field(default_factory=ModelConfig)
    loss:       LossConfig       = field(default_factory=LossConfig)
    optim:      OptimConfig      = field(default_factory=OptimConfig)
    curriculum: CurriculumConfig = field(default_factory=CurriculumConfig)
    datasets:   DatasetConfig    = field(default_factory=DatasetConfig)
    logging:    LoggingConfig    = field(default_factory=LoggingConfig)

    seed:            int  = 1234
    mixed_precision: bool = True
    compile_model:   bool = True   # torch.compile — ~15 % faster; set False to debug

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model":      self.model.to_dict(),
            "loss":       self.loss.to_dict(),
            "optim":      self.optim.to_dict(),
            "curriculum": self.curriculum.to_dict(),
            "datasets":   self.datasets.to_dict(),
            "logging":    self.logging.to_dict(),
            "seed":            self.seed,
            "mixed_precision": self.mixed_precision,
            "compile_model":   self.compile_model,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrainConfig":
        return cls(
            model      = ModelConfig.from_dict(d.get("model", {})),
            loss       = LossConfig.from_dict(d.get("loss", {})),
            optim      = OptimConfig.from_dict(d.get("optim", {})),
            curriculum = CurriculumConfig.from_dict(d.get("curriculum", {})),
            datasets   = DatasetConfig.from_dict(d.get("datasets", {})),
            logging    = LoggingConfig.from_dict(d.get("logging", {})),
            seed             = d.get("seed", 1234),
            mixed_precision  = d.get("mixed_precision", True),
            compile_model    = d.get("compile_model", False),
        )

    def save(self, path: str) -> None:
        import os
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def from_file(cls, path: str) -> "TrainConfig":
        with open(path) as f:
            return cls.from_dict(json.load(f))
