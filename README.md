# DocuPriv

DocuPriv anonymizes legal documents (French first) entirely on your own computer. It finds the
names, organizations, addresses, contact details, identifiers, dates and amounts in a contract,
a court decision or a quote, replaces them with tokens, and lets you review every decision before
you export the result. No document, text or telemetry leaves the machine: the detection model runs
locally through ONNX Runtime, on the CPU.

The interface is in French.

## What it does

- **Input:** PDF, Word (`.docx`), text and Markdown files.
- **Detection:** a fine-tuned bidirectional Qwen3 0.6B token classifier (INT8, ONNX), with a regex
  safety net for e-mail addresses, phone numbers, IBANs, SIRET/SIREN numbers and dates, then span
  clean-up, a reranker and confidence thresholds. Long documents are read in overlapping windows.
- **Review:** the original and the anonymized text side by side, an entity directory grouped by
  person or organization, a queue of doubtful passages to arbitrate, manual masking of any
  selection, and per-entity "leave in clear" decisions.
- **Output:** an anonymized Markdown file and an audit report for each document.

### Reversible and irreversible modes

The mode is chosen in the settings and shown on every document.

- **Reversible** (default): each entity gets a numbered token such as `[PERSON_01]`. The
  token-to-original table is stored encrypted on the machine (key in the local data folder), so you
  can re-identify the text later.
- **Irreversible:** entities become `[REDACTED:PERSON]`; no correspondence table is kept and the
  audit report holds character offsets only, never source text. An irreversible export cannot be
  undone; the interface asks for an explicit confirmation.

## Installing

Download the zip for your system from the [Releases](../../releases) page, unzip it, and run
`DocuPriv.exe` (Windows 10/11 x64) or `DocuPriv.app` (macOS 14 or later). Neither Python nor an
Internet connection is needed. 8 GB of memory is the minimum, 16 GB is recommended.

The builds are **not signed**:

- Windows SmartScreen warns about an unknown publisher: choose "More info", then "Run anyway".
- macOS Gatekeeper refuses to open the app the first time: right-click it, choose "Open", then
  confirm. On recent macOS versions you may have to allow it in System Settings > Privacy &
  Security.

Settings, projects and the encryption key live in `%APPDATA%\DocuPriv` (Windows),
`~/Library/Application Support/DocuPriv` (macOS) or `~/.local/share/docupriv` (Linux).

To check an installation offline, run `DocuPriv.exe --selftest` (or
`DocuPriv.app/Contents/MacOS/DocuPriv --selftest`) and read `logs/selftest.json` in the data folder.

## Building from source

Requirements: Python 3.11 or later (3.13 is what the releases use), Node.js 22, and the model
package `onnx_v9_long`, published as the `onnx_v9_long.zip` asset of the `model-onnx-v9-long`
release. Unzip it into `models/onnx_v9_long/` at the root of this repository; every file is checked
against its `manifest.json` (SHA-256) before loading.

```bash
python -m venv .venv
.venv/bin/pip install -e .            # Windows: .venv\Scripts\pip install -e .
cd frontend && npm ci && npm run build:public && cd ..
.venv/bin/docupriv ui                 # the desktop application
.venv/bin/docupriv process contract.pdf
```

Other commands: `docupriv init` (create the default configuration and folders) and
`docupriv watch` (process new files dropped into the input folder).

To produce the packaged application:

```bash
python scripts/make_build_kit.py --platform windows   # or macos
```

This writes a self-contained build kit (sources, interface, model, PyInstaller specification).
On Windows, run `build_windows.bat` inside it; on macOS, `build_macos.sh`. Both install the
release dependencies (no PyTorch), build with PyInstaller and refuse to archive anything unless a
self-test anonymizes a synthetic contract with the real model. The `Build macOS` GitHub workflow
does the same on a hosted Mac.

## Repository layout

- `src/docupriv/` — the application: ingestion, detection, anonymization, audit reports,
  desktop bridge and command line.
- `frontend/` — the React interface, served by the desktop window (pywebview).
- `packaging/` — PyInstaller specification and build scripts.
- `scripts/make_build_kit.py` — assembles a build kit; `scripts/serve_ui.py` serves the interface
  in a browser for development.

## The model

The detector is a token classifier fine-tuned from Qwen3-0.6B (Apache 2.0), with bidirectional
attention, exported to ONNX and quantized to INT8. The released weights are distributed with the
application. The training data and the training recipe are not part of this repository.

## License

DocuPriv is free software under the GNU Affero General Public License, version 3 or (at your
option) any later version. See [LICENSE](LICENSE). If you run a modified version for users over a
network, the AGPL requires you to offer them its source code.
