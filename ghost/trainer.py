from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import keras
import numpy as np

from ghost.config import (
    ARTIFACTS_DIR,
    DEFAULT_EVAL_PATH,
    DEFAULT_HISTORY_PATH,
    DEFAULT_METADATA_PATH,
    DEFAULT_WEIGHTS_PATH,
    ModelConfig,
)
from ghost.metrics import compute_biometric_metrics, evaluate_at_threshold
from ghost.model import build_siamese_model
from ghost.synth import generate_siamese_dataset


@dataclass
class TrainSpec:
    num_signers: int = 40
    pairs_per_signer: int = 20
    skilled_ratio: float = 0.65
    epochs: int = 12
    batch_size: int = 40
    val_fraction: float = 0.22
    seed: int = 42


class SiameseEpochCallback(keras.callbacks.Callback):
    """Stream epoch-level loss and biometric validation metrics (ROC-AUC, EER, Acc)."""

    def __init__(
        self,
        val_x1: np.ndarray,
        val_x2: np.ndarray,
        val_y: np.ndarray,
        on_epoch: Optional[Callable[[int, Dict[str, float]], None]] = None,
        should_stop: Optional[Callable[[], bool]] = None,
    ):
        super().__init__()
        self.val_x1 = val_x1
        self.val_x2 = val_x2
        self.val_y = val_y
        self.on_epoch = on_epoch
        self.should_stop = should_stop
        self.history_records: List[Dict[str, float]] = []
        self.best_auc: float = -1.0
        self.best_weights = None

    def on_epoch_end(self, epoch: int, logs: Optional[dict] = None) -> None:
        logs = logs or {}
        dists = self.model([self.val_x1, self.val_x2], training=False).numpy().ravel()
        bio = compute_biometric_metrics(self.val_y, dists)

        if bio.roc_auc > self.best_auc:
            self.best_auc = float(bio.roc_auc)
            self.best_weights = self.model.get_weights()

        record = {
            "epoch": float(epoch + 1),
            "loss": float(logs.get("loss", 0.0)),
            "val_loss": float(logs.get("val_loss", 0.0)),
            "val_auc": float(bio.roc_auc),
            "val_eer": float(bio.eer),
            "val_acc": float(bio.accuracy_at_eer),
            "eer_threshold": float(bio.eer_threshold),
        }
        self.history_records.append(record)
        if self.on_epoch is not None:
            self.on_epoch(epoch + 1, record)
        if self.should_stop is not None and self.should_stop():
            self.model.stop_training = True


def split_by_signer(
    x1: np.ndarray,
    x2: np.ndarray,
    y: np.ndarray,
    ptypes: np.ndarray,
    sids: np.ndarray,
    val_fraction: float = 0.22,
    seed: int = 42,
) -> Tuple[Tuple[np.ndarray, ...], Tuple[np.ndarray, ...]]:
    """
    Split pairs strictly by signer identity so validation evaluates true
    cross-identity generalization without signer leakage.
    """
    unique_sids = np.unique(sids)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(unique_sids)
    n_val = max(2, int(round(len(shuffled) * val_fraction)))
    val_set = set(shuffled[:n_val].tolist())

    val_mask = np.isin(sids, list(val_set))
    train_mask = ~val_mask

    train_split = (x1[train_mask], x2[train_mask], y[train_mask], ptypes[train_mask], sids[train_mask])
    val_split = (x1[val_mask], x2[val_mask], y[val_mask], ptypes[val_mask], sids[val_mask])
    return train_split, val_split


def train_and_evaluate(
    config: ModelConfig,
    spec: TrainSpec,
    on_epoch: Optional[Callable[[int, Dict[str, float]], None]] = None,
    on_status: Optional[Callable[[str], None]] = None,
    should_stop: Optional[Callable[[], bool]] = None,
    save_artifacts: bool = True,
) -> Tuple[keras.Model, keras.Model, ModelConfig, List[Dict[str, float]], dict]:
    """Generate signer-disjoint dataset, train Siamese model, calibrate EER threshold, and cache evaluation."""
    if on_status:
        on_status(f"Synthesizing {spec.num_signers} signer identities ({spec.num_signers * spec.pairs_per_signer} pairs)...")

    x1, x2, y, ptypes, sids, _ = generate_siamese_dataset(
        num_signers=spec.num_signers,
        genuine_per_signer=10,
        skilled_per_signer=8,
        pairs_per_signer=spec.pairs_per_signer,
        skilled_ratio=spec.skilled_ratio,
        seed=spec.seed,
    )
    (tr_x1, tr_x2, tr_y, _, _), (va_x1, va_x2, va_y, va_ptypes, va_sids) = split_by_signer(
        x1, x2, y, ptypes, sids, val_fraction=spec.val_fraction, seed=spec.seed
    )

    if on_status:
        on_status(
            f"Building {config.backbone} Siamese CNN (emb={config.embedding_dim}, loss={config.loss_type})..."
        )
    siamese, encoder = build_siamese_model(config)

    cb = SiameseEpochCallback(va_x1, va_x2, va_y, on_epoch=on_epoch, should_stop=should_stop)
    if on_status:
        on_status(f"Training on {len(tr_y)} pairs | Validating on {len(va_y)} unseen-signer pairs...")

    siamese.fit(
        x=[tr_x1, tr_x2],
        y=tr_y,
        validation_data=([va_x1, va_x2], va_y),
        epochs=spec.epochs,
        batch_size=spec.batch_size,
        shuffle=True,
        verbose=0,
        callbacks=[cb],
    )

    if cb.best_weights is not None:
        siamese.set_weights(cb.best_weights)
        if on_status:
            on_status(f"Restored best validation checkpoint (AUC={cb.best_auc:.4f}).")

    if on_status:
        on_status("Calibrating optimal Equal Error Rate (EER) decision threshold...")

    emb1 = encoder.predict(va_x1, batch_size=64, verbose=0)
    emb2 = encoder.predict(va_x2, batch_size=64, verbose=0)
    dists = np.linalg.norm(emb1 - emb2, axis=1)
    bio = compute_biometric_metrics(va_y, dists)
    stats = evaluate_at_threshold(va_y, dists, bio.eer_threshold)

    calibrated_cfg = ModelConfig(
        backbone=config.backbone,
        embedding_dim=config.embedding_dim,
        loss_type=config.loss_type,
        margin=config.margin,
        dropout_rate=config.dropout_rate,
        learning_rate=config.learning_rate,
        threshold=round(float(bio.eer_threshold), 4),
    )

    eval_bundle = {
        "emb1": emb1.astype(np.float32),
        "emb2": emb2.astype(np.float32),
        "distances": dists.astype(np.float32),
        "y_val": va_y.astype(np.int32),
        "pair_types": va_ptypes.astype(np.int32),
        "signer_ids": va_sids.astype(np.int32),
        "roc_auc": float(bio.roc_auc),
        "eer": float(bio.eer),
        "eer_threshold": float(bio.eer_threshold),
        "accuracy": float(stats["accuracy"]),
    }

    if save_artifacts:
        save_model_artifacts(siamese, calibrated_cfg, cb.history_records, eval_bundle)
        if on_status:
            on_status(
                f"Saved model artifacts | AUC={bio.roc_auc:.4f}, EER={bio.eer * 100:.2f}%, "
                f"Threshold={calibrated_cfg.threshold:.3f}"
            )

    return siamese, encoder, calibrated_cfg, cb.history_records, eval_bundle


def save_model_artifacts(
    siamese: keras.Model,
    config: ModelConfig,
    history_records: List[Dict[str, float]],
    eval_bundle: dict,
    out_dir: Path = ARTIFACTS_DIR,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    siamese.save_weights(str(out_dir / DEFAULT_WEIGHTS_PATH.name))
    (out_dir / DEFAULT_METADATA_PATH.name).write_text(
        json.dumps(config.to_dict(), indent=2), encoding="utf-8"
    )
    (out_dir / DEFAULT_HISTORY_PATH.name).write_text(
        json.dumps(history_records, indent=2), encoding="utf-8"
    )
    np.savez_compressed(
        out_dir / DEFAULT_EVAL_PATH.name,
        emb1=eval_bundle["emb1"],
        emb2=eval_bundle["emb2"],
        distances=eval_bundle["distances"],
        y_val=eval_bundle["y_val"],
        pair_types=eval_bundle["pair_types"],
        signer_ids=eval_bundle["signer_ids"],
    )


def load_saved_artifacts(
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> Optional[Tuple[keras.Model, keras.Model, ModelConfig, List[Dict[str, float]], dict]]:
    weights_path = artifacts_dir / DEFAULT_WEIGHTS_PATH.name
    meta_path = artifacts_dir / DEFAULT_METADATA_PATH.name
    if not weights_path.exists() or not meta_path.exists():
        return None

    cfg_dict = json.loads(meta_path.read_text(encoding="utf-8"))
    config = ModelConfig.from_dict(cfg_dict)
    siamese, encoder = build_siamese_model(config, compile_model=False)
    siamese.load_weights(str(weights_path))

    hist_path = artifacts_dir / DEFAULT_HISTORY_PATH.name
    history_records: List[Dict[str, float]] = []
    if hist_path.exists():
        history_records = json.loads(hist_path.read_text(encoding="utf-8"))

    eval_bundle: dict = {}
    eval_path = artifacts_dir / DEFAULT_EVAL_PATH.name
    if eval_path.exists():
        data = np.load(eval_path)
        distances = data["distances"]
        y_val = data["y_val"]
        bio = compute_biometric_metrics(y_val, distances)
        stats = evaluate_at_threshold(y_val, distances, config.threshold)
        eval_bundle = {
            "emb1": data["emb1"],
            "emb2": data["emb2"],
            "distances": distances,
            "y_val": y_val,
            "pair_types": data["pair_types"],
            "signer_ids": data["signer_ids"],
            "roc_auc": float(bio.roc_auc),
            "eer": float(bio.eer),
            "eer_threshold": float(bio.eer_threshold),
            "accuracy": float(stats["accuracy"]),
        }

    return siamese, encoder, config, history_records, eval_bundle
