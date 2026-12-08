"""Deploy GHOST Web Studio to Hugging Face Spaces (Docker SDK)."""

from __future__ import annotations

import argparse
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent

SPACE_README_TEMPLATE = """---
title: GHOST Signature Tomography
emoji: 🖋️
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# GHOST — Graphometric Holistic Offline Signature Tomography

Live forensic signature verification studio powered by a weight-tied **Siamese ResNet-SE CNN**, **Siamese Grad-CAM**, **Graphometric Telemetry**, and a **1:N Biometric Signer Vault**.
"""


def _ignore_non_web(src: str, names: list[str]) -> list[str]:
    ignored: list[str] = []
    src_path = Path(src)
    for name in names:
        if name in {"__pycache__", ".pytest_cache", "ui"} and (src_path / name).is_dir():
            ignored.append(name)
        elif name.endswith((".pyc", ".pyo")):
            ignored.append(name)
    return ignored


def stage_space_bundle(stage_dir: Path) -> tuple[int, float]:
    """Copy only the lean files needed for the Hugging Face Docker Space."""
    (stage_dir / "README.md").write_text(SPACE_README_TEMPLATE, encoding="utf-8")

    for filename in ("Dockerfile", "requirements-web.txt", "web_app.py"):
        src = PROJECT_ROOT / filename
        if not src.exists():
            raise FileNotFoundError(f"Missing required deployment file: {src}")
        shutil.copy2(src, stage_dir / filename)

    for folder in ("web", "ghost", "artifacts", "vault"):
        src_dir = PROJECT_ROOT / folder
        if not src_dir.exists():
            raise FileNotFoundError(f"Missing required deployment directory: {src_dir}")
        shutil.copytree(src_dir, stage_dir / folder, ignore=_ignore_non_web)

    files = [p for p in stage_dir.rglob("*") if p.is_file()]
    total_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
    return len(files), total_mb


def main() -> int:
    parser = argparse.ArgumentParser(description="Deploy GHOST Web Studio to Hugging Face Spaces")
    parser.add_argument("--space-name", default="ghost-signature-tomography", help="Target Space name")
    parser.add_argument("--private", action="store_true", help="Create Space as private (default: public)")
    parser.add_argument("--dry-run", action="store_true", help="Stage bundle and verify size without uploading")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = Path(tmp) / "space"
        stage_dir.mkdir(parents=True, exist_ok=True)
        file_count, total_mb = stage_space_bundle(stage_dir)
        print(f"[GHOST Deploy] Staged {file_count} files ({total_mb:.2f} MB) for Hugging Face Docker Space.")

        if args.dry_run:
            for p in sorted(stage_dir.rglob("*")):
                if p.is_file():
                    print(f"  - {p.relative_to(stage_dir)}")
            print("[GHOST Deploy] Dry-run complete.")
            return 0

        api = HfApi()
        try:
            user_info = api.whoami()
            username = user_info.get("name")
            if not username:
                raise RuntimeError("Could not determine Hugging Face username.")
        except Exception as exc:
            print(
                "\n[ERROR] Not logged in to Hugging Face.\n"
                "1. Create a Write access token at: https://huggingface.co/settings/tokens\n"
                "2. Log in interactively:\n"
                '   & "C:\\Users\\Riphah\\anaconda3\\Scripts\\hf.exe" auth login\n'
                "3. Re-run: & \"C:\\Users\\Riphah\\anaconda3\\python.exe\" deploy_hf.py"
            )
            print(f"Details: {exc}")
            return 1

        repo_id = f"{username}/{args.space_name}"
        print(f"[GHOST Deploy] Creating/updating Space: {repo_id} (private={args.private})...")
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk="docker",
            private=args.private,
            exist_ok=True,
        )
        print("[GHOST Deploy] Uploading Space bundle...")
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=repo_id,
            repo_type="space",
            commit_message="Deploy GHOST Web Studio (Docker)",
        )
        hf_space_url = f"https://huggingface.co/spaces/{repo_id}"
        direct_url = f"https://{username.lower()}-{args.space_name.lower()}.hf.space"
        print("\n[GHOST Deploy] Upload complete! Hugging Face is building your Docker Space (~3-5 min):")
        print(f"  Space Page : {hf_space_url}")
        print(f"  Direct App : {direct_url}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
