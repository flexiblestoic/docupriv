# Changelog

## 0.1.0

First public release.

- Local anonymization of PDF, Word, text and Markdown documents with a fine-tuned Qwen3 0.6B
  token classifier (ONNX INT8, CPU), a regex safety net, span clean-up, a reranker and confidence
  thresholds.
- Reversible mode (encrypted token table) and irreversible mode (no table, offsets-only audit).
- Review interface: side-by-side original and anonymized text, entity directory, arbitration of
  doubtful passages, manual masking, per-entity decisions, explicit confirmation for irreversible
  exports.
- Packaged applications for Windows and macOS (unsigned), with an offline self-test.
