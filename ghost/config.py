from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
VAULT_DIR = PROJECT_ROOT / "vault"

IMG_HEIGHT = 96
IMG_WIDTH = 144
IMG_SHAPE = (IMG_HEIGHT, IMG_WIDTH, 1)

DEFAULT_WEIGHTS_PATH = ARTIFACTS_DIR / "ghost_siamese.weights.h5"
DEFAULT_METADATA_PATH = ARTIFACTS_DIR / "model_meta.json"
DEFAULT_HISTORY_PATH = ARTIFACTS_DIR / "training_history.json"
DEFAULT_EVAL_PATH = ARTIFACTS_DIR / "eval_cache.npz"


@dataclass
class ModelConfig:
    backbone: str = "resnet_se"
    embedding_dim: int = 128
    loss_type: str = "contrastive"
    margin: float = 1.15
    dropout_rate: float = 0.25
    learning_rate: float = 8e-4
    threshold: float = 0.55

    def to_dict(self) -> dict:
        return {
            "backbone": self.backbone,
            "embedding_dim": self.embedding_dim,
            "loss_type": self.loss_type,
            "margin": self.margin,
            "dropout_rate": self.dropout_rate,
            "learning_rate": self.learning_rate,
            "threshold": self.threshold,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        valid_keys = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid_keys}
        return cls(**filtered)
