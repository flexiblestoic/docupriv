"""Assemble the DocuPriv build kit for PyInstaller.

The kit is a self-contained folder to copy to the build machine (Windows by default, macOS with
``--platform macos``):

    build/windows-kit/   (build/macos-kit/ holds build_macos.sh and LISEZMOI-BUILD-MAC.txt instead)
        build_windows.bat, docupriv.spec, requirements-build.txt, LISEZMOI-BUILD.txt, build-info.json
        src/docupriv/            Python package (no caches)
        frontend/dist/           React interface, built here
        models/onnx_v9_long/     production model: files listed in manifest.json only

The model package is checked against its manifest (SHA-256) before it is copied, so a corrupted
model is never shipped. No ``.env``, configuration, project or key file is copied.

Usage: .venv/bin/python scripts/make_build_kit.py [--platform windows|macos] [--out DIR] [--skip-frontend]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from docupriv.onnx_production import MANIFEST, verify_package  # noqa: E402

# Mechanistic assets the released application reads (NumPy copies; no PyTorch at run time).
RUNTIME_ASSETS = ("proc_role_knob.npz", "finance_probe_layer14_0p6b.npz")

PACKAGING_FILES = {
    "windows": ("build_windows.bat", "docupriv.spec", "requirements-build.txt", "LISEZMOI-BUILD.txt"),
    "macos": ("build_macos.sh", "docupriv.spec", "requirements-build.txt", "LISEZMOI-BUILD-MAC.txt"),
}


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def build_kit(out: Path, skip_frontend: bool = False, platform: str = "windows") -> Path:
    if not skip_frontend:
        # The released interface has no laboratory tools ("build:public" swaps in their stub).
        npm = "npm.cmd" if sys.platform == "win32" else "npm"
        subprocess.run([npm, "run", "build:public"], cwd=ROOT / "frontend", check=True)
    if not (ROOT / "frontend" / "dist" / "index.html").is_file():
        raise SystemExit("frontend/dist/index.html missing: build the frontend first")

    # The packaged application has no PyTorch: it reads the finance probe and the steering vector
    # from their NumPy copies, which are part of the repository.
    assets = ROOT / "src" / "docupriv" / "mechanistic" / "assets"
    for name in RUNTIME_ASSETS:
        if not (assets / name).is_file():
            raise SystemExit(f"{name} missing from {assets}")

    model_src = ROOT / "models" / "onnx_v9_long"
    manifest = verify_package(model_src)

    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)

    for name in PACKAGING_FILES[platform]:
        data = (ROOT / "packaging" / name).read_bytes().replace(b"\r\n", b"\n")
        if platform == "windows" and (name.endswith(".bat") or name.endswith(".txt")):
            # Windows tools expect CRLF line endings; bash on macOS needs LF.
            data = data.replace(b"\n", b"\r\n")
        (out / name).write_bytes(data)
        if name.endswith(".sh"):
            (out / name).chmod(0o755)

    # The application package only; research assets (other steering vectors, the role head, the
    # PyTorch originals) stay out of the build.
    shutil.copytree(
        ROOT / "src" / "docupriv",
        out / "src" / "docupriv",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.egg-info", "assets"),
    )
    (out / "src" / "docupriv" / "mechanistic" / "assets").mkdir()
    for name in RUNTIME_ASSETS:
        shutil.copy2(assets / name, out / "src" / "docupriv" / "mechanistic" / "assets" / name)
    shutil.copytree(ROOT / "frontend" / "dist", out / "frontend" / "dist")

    model_dst = out / "models" / "onnx_v9_long"
    model_dst.mkdir(parents=True)
    for name in [*manifest["files"], MANIFEST]:
        shutil.copy2(model_src / name, model_dst / name)
    verify_package(model_dst)

    info = {
        "source_commit": _git("rev-parse", "HEAD"),
        "uncommitted_changes": bool(_git("status", "--porcelain")),
        "model": manifest.get("source_model"),
        "model_format": manifest.get("format"),
        "platform": platform,
    }
    (out / "build-info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--platform", choices=sorted(PACKAGING_FILES), default="windows",
                        help="target system of the kit (default: windows)")
    parser.add_argument("--out", type=Path, help="kit folder (default: build/<platform>-kit)")
    parser.add_argument("--skip-frontend", action="store_true", help="reuse frontend/dist as is")
    args = parser.parse_args()
    out = args.out or ROOT / "build" / f"{args.platform}-kit"
    out = build_kit(out.resolve(), skip_frontend=args.skip_frontend, platform=args.platform)
    size = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"build kit ready: {out} ({size / 1e6:.0f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
