from __future__ import annotations

import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import keras
import numpy as np
from PIL import Image

from ghost.config import VAULT_DIR
from ghost.metrics import distance_to_confidence
from ghost.preprocess import normalize_signature
from ghost.synth import create_signer_blueprint, render_genuine, render_skilled_forgery


@dataclass
class EnrolledSigner:
    signer_id: str
    display_name: str
    note: str
    created_at: str
    sample_paths: List[Path]
    samples_norm: List[np.ndarray]
    embeddings: Optional[np.ndarray] = None  # (N, D)
    centroid: Optional[np.ndarray] = None    # (D,)


@dataclass
class IdentificationHit:
    signer_id: str
    display_name: str
    min_distance: float
    mean_distance: float
    confidence: float
    is_match: bool


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip().lower()).strip("_")
    return slug or "signer"


class SignerVault:
    """Persistent local biometric vault for enrolled reference signatures."""

    def __init__(self, root: Path = VAULT_DIR):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._signers: Dict[str, EnrolledSigner] = {}

    def load_all(self, encoder: Optional[keras.Model] = None) -> List[EnrolledSigner]:
        self._signers.clear()
        if not self.root.exists():
            return []

        for folder in sorted(self.root.iterdir()):
            if not folder.is_dir():
                continue
            meta_file = folder / "meta.json"
            if not meta_file.exists():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                continue

            sample_paths = sorted(folder.glob("sample_*.png"))
            if not sample_paths:
                continue

            samples = [normalize_signature(p) for p in sample_paths]
            signer = EnrolledSigner(
                signer_id=folder.name,
                display_name=str(meta.get("display_name", folder.name)),
                note=str(meta.get("note", "")),
                created_at=str(meta.get("created_at", "")),
                sample_paths=sample_paths,
                samples_norm=samples,
            )
            if encoder is not None:
                self._embed_signer(signer, encoder)
            self._signers[signer.signer_id] = signer

        return list(self._signers.values())

    def _embed_signer(self, signer: EnrolledSigner, encoder: keras.Model) -> None:
        if not signer.samples_norm:
            return
        batch = np.stack(signer.samples_norm, axis=0)[..., np.newaxis].astype(np.float32)
        embs = encoder.predict(batch, verbose=0)
        centroid = embs.mean(axis=0)
        norm = float(np.linalg.norm(centroid))
        if norm > 1e-7:
            centroid = centroid / norm
        signer.embeddings = embs
        signer.centroid = centroid

    def refresh_embeddings(self, encoder: keras.Model) -> None:
        for signer in self._signers.values():
            self._embed_signer(signer, encoder)

    def list_signers(self) -> List[EnrolledSigner]:
        return list(self._signers.values())

    def get_signer(self, signer_id: str) -> Optional[EnrolledSigner]:
        return self._signers.get(signer_id)

    def enroll_signer(
        self,
        display_name: str,
        samples_norm: List[np.ndarray],
        note: str = "",
        encoder: Optional[keras.Model] = None,
    ) -> EnrolledSigner:
        if not samples_norm:
            raise ValueError("At least one signature sample is required for enrollment.")

        base_slug = _slugify(display_name)
        signer_id = base_slug
        idx = 2
        while (self.root / signer_id).exists():
            signer_id = f"{base_slug}_{idx}"
            idx += 1

        folder = self.root / signer_id
        folder.mkdir(parents=True, exist_ok=True)

        saved_paths: List[Path] = []
        clean_samples: List[np.ndarray] = []
        for i, arr in enumerate(samples_norm, start=1):
            normed = normalize_signature(1.0 - arr) if arr.max() <= 1.0 and arr.mean() > 0.7 else arr
            if normed.max() <= 0.05:
                normed = arr
            out_path = folder / f"sample_{i:02d}.png"
            # Save dark ink on white background for clean human preview
            preview = ((1.0 - np.clip(normed, 0.0, 1.0)) * 255.0).astype(np.uint8)
            Image.fromarray(preview, mode="L").save(out_path)
            saved_paths.append(out_path)
            clean_samples.append(normed.astype(np.float32))

        created_at = datetime.now().strftime("%Y-%m-%d %H:%M")
        meta = {
            "display_name": display_name.strip(),
            "note": note.strip(),
            "created_at": created_at,
        }
        (folder / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        signer = EnrolledSigner(
            signer_id=signer_id,
            display_name=display_name.strip(),
            note=note.strip(),
            created_at=created_at,
            sample_paths=saved_paths,
            samples_norm=clean_samples,
        )
        if encoder is not None:
            self._embed_signer(signer, encoder)
        self._signers[signer_id] = signer
        return signer

    def delete_signer(self, signer_id: str) -> None:
        folder = self.root / signer_id
        if folder.exists():
            shutil.rmtree(folder, ignore_errors=True)
        self._signers.pop(signer_id, None)

    def identify_probe(
        self,
        probe_norm: np.ndarray,
        encoder: keras.Model,
        threshold: float,
    ) -> List[IdentificationHit]:
        """Rank all enrolled signers against a probe signature."""
        if not self._signers:
            return []

        probe_emb = encoder.predict(probe_norm[np.newaxis, ..., np.newaxis], verbose=0)[0]
        hits: List[IdentificationHit] = []
        for signer in self._signers.values():
            if signer.embeddings is None:
                self._embed_signer(signer, encoder)
            dists = np.linalg.norm(signer.embeddings - probe_emb[None, :], axis=1)
            min_d = float(np.min(dists))
            mean_d = float(np.mean(dists))
            conf = distance_to_confidence(min_d, threshold)
            hits.append(
                IdentificationHit(
                    signer_id=signer.signer_id,
                    display_name=signer.display_name,
                    min_distance=min_d,
                    mean_distance=mean_d,
                    confidence=conf,
                    is_match=(min_d <= threshold),
                )
            )
        hits.sort(key=lambda h: h.min_distance)
        return hits

    def seed_demo_signers(self, encoder: Optional[keras.Model] = None) -> None:
        """Populate initial demonstration signers when the vault is empty."""
        if any(self.root.iterdir()):
            self.load_all(encoder=encoder)
            return

        rng = np.random.default_rng(2026)
        demo_profiles: List[Tuple[str, str]] = [
            ("Ayesha Tariq", "Finance Director — Authorized Signatory"),
            ("Bilal Mahmood", "Lead Auditor — Vault Keyholder"),
            ("Dr. Sana Farooq", "Academic Registrar"),
            ("Hamza Qureshi", "Operations VP"),
            ("Zainab Raza", "Treasury Officer"),
        ]
        for idx, (name, note) in enumerate(demo_profiles):
            bp = create_signer_blueprint(1000 + idx, rng)
            samples = [render_genuine(bp, rng) for _ in range(4)]
            signer = self.enroll_signer(name, samples, note=note, encoder=encoder)
            # Store one simulated skilled forgery sample separately for quick testing
            forgery = render_skilled_forgery(bp, rng)
            forgery_preview = ((1.0 - np.clip(forgery, 0.0, 1.0)) * 255.0).astype(np.uint8)
            Image.fromarray(forgery_preview, mode="L").save(
                self.root / signer.signer_id / "probe_skilled_forgery.png"
            )
