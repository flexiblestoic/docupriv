# PyInstaller specification of the DocuPriv desktop application.
#
# Folder mode ("onedir"): dist/DocuPriv/ holds DocuPriv(.exe) and _internal/ (interpreter,
# libraries, frontend, model). Run from the build kit made by scripts/make_build_kit.py, where this
# file sits next to src/, frontend/dist/ and models/onnx_v9_long/:
#     pyinstaller --noconfirm docupriv.spec
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules, copy_metadata

ROOT = Path(SPECPATH)

datas = [
    (str(ROOT / "frontend" / "dist"), "frontend/dist"),
    (str(ROOT / "models" / "onnx_v9_long"), "models/onnx_v9_long"),
    (str(ROOT / "src" / "docupriv" / "mechanistic" / "assets"), "docupriv/mechanistic/assets"),
]
# transformers checks the installed versions of its dependencies through package metadata.
for dist in ("transformers", "tokenizers", "huggingface-hub", "safetensors", "numpy", "packaging",
             "filelock", "regex", "tqdm", "pyyaml", "onnxruntime"):
    try:
        datas += copy_metadata(dist)
    except Exception:
        pass

hiddenimports = collect_submodules("docupriv") + [
    "docx",
    "pypdf",
    "webview",
]

# Research and optional libraries never used by the release edition. PyTorch is excluded too
#: the model runs on ONNX Runtime and the mechanistic readers on NumPy (.npz assets).
excludes = [
    "torch", "torchvision", "torchaudio",
    "tkinter", "matplotlib", "pandas", "scipy", "sklearn", "lightgbm", "IPython", "jupyter",
    "pytest", "gliner", "gliner2", "peft", "spacy", "presidio_analyzer", "kreuzberg",
    "llama_cpp", "datasets", "accelerate", "bitsandbytes", "triton", "onnx", "onnxscript",
    "playwright", "openai", "lightning", "tensorboard",
]

a = Analysis(
    [str(ROOT / "src" / "docupriv" / "desktop.py")],
    pathex=[str(ROOT / "src")],
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=excludes,
    # transformers reads its own source at import time (docstrings, inspect).
    module_collection_mode={"transformers": "pyz+py"},
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="DocuPriv",
    console=False,
    upx=False,
    icon=None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="DocuPriv", upx=False)

# macOS: wrap the folder in an application bundle, dist/DocuPriv.app (macOS build).
# The executable lives in DocuPriv.app/Contents/MacOS/DocuPriv. PyInstaller signs the bundle
# ad hoc (no Apple Developer ID): enough to run on Apple Silicon, Gatekeeper still asks once.
if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="DocuPriv.app",
        icon=None,
        bundle_identifier="fr.docupriv.app",
        info_plist={
            "CFBundleName": "DocuPriv",
            "CFBundleDisplayName": "DocuPriv",
            "CFBundleShortVersionString": "0.1.0",
            # onnxruntime 1.29 ships macOS wheels for macOS 14 and later only.
            "LSMinimumSystemVersion": "14.0",
            "NSHighResolutionCapable": True,
            # The interface is served from 127.0.0.1 (pywebview http_server): allow local HTTP.
            "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        },
    )
