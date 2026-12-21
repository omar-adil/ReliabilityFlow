from .config import (
    ModelConfig,
    LossConfig,
    OptimConfig,
    StageConfig,
    CurriculumConfig,
    DatasetConfig,
    LoggingConfig,
    TrainConfig,
)

# LogConfig is an alias kept for backwards compatibility
LogConfig = LoggingConfig

__all__ = [
    "ModelConfig",
    "LossConfig",
    "OptimConfig",
    "StageConfig",
    "CurriculumConfig",
    "DatasetConfig",
    "LoggingConfig",
    "LogConfig",
    "TrainConfig",
]
