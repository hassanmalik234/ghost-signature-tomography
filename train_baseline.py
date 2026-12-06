"""Train and calibrate the baseline GHOST Siamese signature verification model."""

from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

from ghost.config import ModelConfig
from ghost.trainer import TrainSpec, train_and_evaluate
from ghost.vault import SignerVault


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GHOST Siamese Signature Verification Network")
    parser.add_argument("--backbone", default="resnet_se", choices=["resnet_se", "signet_cnn"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--signers", type=int, default=48)
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--loss", default="contrastive", choices=["contrastive", "cosine_margin"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = ModelConfig(
        backbone=args.backbone,
        embedding_dim=128,
        loss_type=args.loss,
        margin=1.15,
        learning_rate=1e-3,
    )
    spec = TrainSpec(
        num_signers=args.signers,
        pairs_per_signer=args.pairs,
        skilled_ratio=0.65,
        epochs=args.epochs,
        batch_size=48,
        seed=args.seed,
    )

    t0 = time.perf_counter()

    def on_epoch(ep: int, rec: dict) -> None:
        print(
            f"Epoch {ep:02d}/{spec.epochs:02d} | "
            f"loss={rec['loss']:.4f} | val_loss={rec['val_loss']:.4f} | "
            f"AUC={rec['val_auc']:.4f} | EER={rec['val_eer'] * 100:.2f}% | "
            f"Acc={rec['val_acc'] * 100:.2f}%",
            flush=True,
        )

    _, encoder, calibrated_cfg, _, eval_bundle = train_and_evaluate(
        config=cfg,
        spec=spec,
        on_epoch=on_epoch,
        on_status=lambda msg: print(f"[GHOST] {msg}", flush=True),
        save_artifacts=True,
    )

    vault = SignerVault()
    vault.seed_demo_signers(encoder=encoder)
    elapsed = time.perf_counter() - t0
    print(
        f"\nCompleted in {elapsed:.1f}s | AUC={eval_bundle['roc_auc']:.4f} | "
        f"EER={eval_bundle['eer'] * 100:.2f}% | Calibrated Threshold={calibrated_cfg.threshold:.4f}"
    )


if __name__ == "__main__":
    main()
