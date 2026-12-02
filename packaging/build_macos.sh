#!/bin/bash
# DocuPriv - macOS build (macOS build).
# Run from the macOS build kit folder (scripts/make_build_kit.py --platform macos), on a Mac or on
# a GitHub Actions macOS runner (.github/workflows/build-macos.yml). Needs Python 3.13 ("python3.13"
# on the PATH, or PYTHON=/path/to/python) and Internet for the first pip install. The produced
# application itself needs neither Python nor Internet.
set -euo pipefail
cd "$(dirname "$0")"

PYTHON="${PYTHON:-python3.13}"
if ! "$PYTHON" --version >/dev/null 2>&1; then
  echo "[DocuPriv] Python 3.13 introuvable ($PYTHON). Installez-le depuis python.org puis relancez."
  exit 1
fi

ARCH="$(uname -m)"   # arm64 (Apple Silicon) or x86_64 (Intel)
if [ ! -d .venv-build ]; then
  echo "[DocuPriv] Creation de l'environnement de build..."
  "$PYTHON" -m venv .venv-build
fi
# shellcheck disable=SC1091
source .venv-build/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-build.txt

echo "[DocuPriv] Compilation PyInstaller ($ARCH)..."
pyinstaller --noconfirm --clean docupriv.spec

echo "[DocuPriv] Auto-test de l'application compilee (sans fenetre)..."
rm -rf selftest-home
set +e
DOCUPRIV_HOME="$PWD/selftest-home" dist/DocuPriv.app/Contents/MacOS/DocuPriv --selftest
SELFTEST_EXIT=$?
set -e
cat selftest-home/logs/selftest.json || true
[ -f selftest-home/logs/error.log ] && cat selftest-home/logs/error.log
if [ "$SELFTEST_EXIT" -ne 0 ]; then
  echo "[DocuPriv] ECHEC de l'auto-test. Rien n'est archive."
  exit 1
fi

echo "[DocuPriv] Archive zip..."
ZIP="DocuPriv-macos-$ARCH.zip"
rm -f "$ZIP"
# ditto keeps the bundle's symbolic links, permissions and ad hoc signature (zip -r does not).
ditto -c -k --sequesterRsrc --keepParent dist/DocuPriv.app "$ZIP"

echo
echo "[DocuPriv] Termine : dist/DocuPriv.app et $ZIP"
