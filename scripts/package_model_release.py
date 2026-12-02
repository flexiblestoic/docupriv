"""Zip the production ONNX model for the macOS build on GitHub Actions (macOS build).

The model (about 700 MB) is not in Git. The workflow .github/workflows/build-macos.yml downloads it
from a release asset of the repository. This script checks the package against its
manifest (SHA-256) and writes ``build/onnx_v9_long.zip`` with the layout the workflow expects
(``onnx_v9_long/<files>``, manifest files only). It uploads nothing; the upload is a separate,
explicit command printed at the end.

Usage: .venv/bin/python scripts/package_model_release.py [--out build/onnx_v9_long.zip]
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from docupriv.onnx_production import MANIFEST, verify_package  # noqa: E402

TAG = "model-onnx-v9-long"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "onnx_v9_long.zip")
    args = parser.parse_args()

    model = ROOT / "models" / "onnx_v9_long"
    manifest = verify_package(model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # The weights are already dense INT8: storing without compression is as small and much faster.
    with zipfile.ZipFile(args.out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name in [*manifest["files"], MANIFEST]:
            archive.write(model / name, f"onnx_v9_long/{name}")
    print(f"model archive ready: {args.out} ({args.out.stat().st_size / 1e6:.0f} MB)")
    print("Upload once to the repository (nothing is sent by this script):")
    print(f'  gh release create {TAG} "{args.out}" --title "ONNX model v9 long (build input)" '
          f'--notes "Model input of the macOS build workflow. Not an application release." --prerelease')
    print("To replace it later:")
    print(f'  gh release upload {TAG} "{args.out}" --clobber')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
