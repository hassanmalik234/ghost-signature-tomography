"""Deploy GHOST Web Studio to Hugging Face Spaces (Static SDK free tier, or Docker SDK for PRO)."""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent

STATIC_README_TEMPLATE = """---
title: GHOST Signature Tomography
emoji: 🖋️
colorFrom: blue
colorTo: indigo
sdk: static
pinned: false
---

# GHOST — Graphometric Holistic Offline Signature Tomography

100% client-side forensic signature verification studio running the trained **Siamese ResNet-SE CNN** (`176,475` parameters), analytic **Siamese Grad-CAM**, **6-stage Otsu preprocessing**, **Graphometric Telemetry**, and **1:N Biometric Signer Vault** directly in your browser.
"""

DOCKER_README_TEMPLATE = """---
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


def stage_static_bundle(stage_dir: Path) -> tuple[int, float]:
    """Copy docs/ static studio + Space README.md for free Hugging Face Static Space."""
    docs_dir = PROJECT_ROOT / "docs"
    if not (docs_dir / "index.html").exists():
        raise FileNotFoundError("Missing docs/index.html. Run export_static_site.py first.")

    shutil.copytree(docs_dir, stage_dir, dirs_exist_ok=True)
    (stage_dir / "README.md").write_text(STATIC_README_TEMPLATE, encoding="utf-8")

    files = [p for p in stage_dir.rglob("*") if p.is_file()]
    total_mb = sum(p.stat().st_size for p in files) / (1024 * 1024)
    return len(files), total_mb


def stage_docker_bundle(stage_dir: Path) -> tuple[int, float]:
    """Copy lean FastAPI + TensorFlow files for Hugging Face Docker Space (requires PRO)."""
    (stage_dir / "README.md").write_text(DOCKER_README_TEMPLATE, encoding="utf-8")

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
    parser.add_argument("--sdk", default="static", choices=["static", "docker"], help="Space SDK (default: static)")
    parser.add_argument("--private", action="store_true", help="Create Space as private (default: public)")
    parser.add_argument("--dry-run", action="store_true", help="Stage bundle and verify size without uploading")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        stage_dir = Path(tmp) / "space"
        stage_dir.mkdir(parents=True, exist_ok=True)
        if args.sdk == "static":
            file_count, total_mb = stage_static_bundle(stage_dir)
        else:
            file_count, total_mb = stage_docker_bundle(stage_dir)

        print(f"[GHOST Deploy] Staged {file_count} files ({total_mb:.2f} MB) for Hugging Face {args.sdk} Space.")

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
                '3. Re-run: & "C:\\Users\\Riphah\\anaconda3\\python.exe" deploy_hf.py'
            )
            print(f"Details: {exc}")
            return 1

        repo_id = f"{username}/{args.space_name}"
        print(f"[GHOST Deploy] Creating/updating {args.sdk} Space: {repo_id} (private={args.private})...")
        api.create_repo(
            repo_id=repo_id,
            repo_type="space",
            space_sdk=args.sdk,
            private=args.private,
            exist_ok=True,
        )
        print("[GHOST Deploy] Uploading Space bundle...")
        api.upload_folder(
            folder_path=str(stage_dir),
            repo_id=repo_id,
            repo_type="space",
            commit_message=f"Deploy GHOST Web Studio ({args.sdk})",
        )
        hf_space_url = f"https://huggingface.co/spaces/{repo_id}"
        suffix = "static.hf.space" if args.sdk == "static" else "hf.space"
        direct_url = f"https://{username.lower()}-{args.space_name.lower()}.{suffix}"
        print("\n[GHOST Deploy] Upload complete!")
        print(f"  Space Page : {hf_space_url}")
        print(f"  Direct App : {direct_url}")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
