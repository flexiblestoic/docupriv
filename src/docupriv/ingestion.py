from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .config import AppConfig


class ExtractionError(RuntimeError):
    pass


class TextExtractor(Protocol):
    name: str

    def extract(self, source: Path) -> str:
        ...


@dataclass(slots=True)
class IngestionResult:
    text: str
    ocr_applied: bool
    extractor_used: str
    warnings: list[str] = field(default_factory=list)


class KreuzbergExtractor:
    name = "kreuzberg"

    def extract(self, source: Path) -> str:
        try:
            import kreuzberg  # type: ignore
        except ImportError as exc:
            raise ExtractionError("Kreuzberg is not installed.") from exc

        for attr in (
            "extract_file_sync",
            "extract_file",
            "extract_text",
            "parse_file",
            "parse",
            "convert_to_text",
        ):
            fn = getattr(kreuzberg, attr, None)
            if fn is None:
                continue
            try:
                result = fn(str(source))
            except TypeError:
                result = fn(source)
            normalized = self._normalize_result(result)
            if normalized:
                return normalized
        raise ExtractionError("Kreuzberg API shape not recognized.")

    def _normalize_result(self, result: object) -> str:
        if isinstance(result, str):
            return result.strip()
        content_attr = getattr(result, "content", None)
        if isinstance(content_attr, str) and content_attr.strip():
            return content_attr.strip()
        text_attr = getattr(result, "text", None)
        if isinstance(text_attr, str) and text_attr.strip():
            return text_attr.strip()
        chunks = getattr(result, "chunks", None)
        if isinstance(chunks, list):
            text_parts = []
            for chunk in chunks:
                if isinstance(chunk, str):
                    text_parts.append(chunk)
                    continue
                chunk_text = getattr(chunk, "text", None)
                if isinstance(chunk_text, str):
                    text_parts.append(chunk_text)
            joined = "\n".join(part for part in text_parts if part).strip()
            if joined:
                return joined
        return ""


class NativeFallbackExtractor:
    name = "native-fallback"

    def extract(self, source: Path) -> str:
        suffix = source.suffix.lower()
        if suffix == ".pdf":
            return self._extract_pdf(source)
        if suffix == ".docx":
            return self._extract_docx(source)
        if suffix in {".txt", ".md"}:
            try:
                return source.read_text(encoding="utf-8")
            except Exception as exc:
                raise ExtractionError(f"Failed reading text/markdown file: {exc}") from exc
        raise ExtractionError(f"Unsupported extension for fallback extractor: {suffix}")

    def _extract_pdf(self, source: Path) -> str:
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError as exc:
            raise ExtractionError("PDF extraction requires 'pypdf'.") from exc

        try:
            reader = PdfReader(str(source))
            chunks: list[str] = []
            for page in reader.pages:
                chunks.append(page.extract_text() or "")
            return "\n".join(chunks).strip()
        except Exception as exc:
            raise ExtractionError(f"PDF fallback extraction failed: {exc}") from exc

    def _extract_docx(self, source: Path) -> str:
        try:
            from docx import Document  # type: ignore
        except ImportError as exc:
            raise ExtractionError("DOCX extraction requires 'python-docx'.") from exc

        try:
            doc = Document(str(source))
            lines = [paragraph.text for paragraph in doc.paragraphs]
            return "\n".join(lines).strip()
        except Exception as exc:
            raise ExtractionError(f"DOCX fallback extraction failed: {exc}") from exc


class PdfOcrExtractor:
    name = "tesseract-ocr"

    def extract(self, source: Path) -> str:
        suffix = source.suffix.lower()
        if suffix != ".pdf":
            raise ExtractionError("OCR extractor supports PDF input only.")

        try:
            import pypdfium2 as pdfium  # type: ignore
            import pytesseract  # type: ignore
        except ImportError as exc:
            raise ExtractionError(
                "OCR fallback requires 'pypdfium2' and 'pytesseract'."
            ) from exc

        text_chunks: list[str] = []
        pdf = pdfium.PdfDocument(str(source))
        try:
            for page_index in range(len(pdf)):
                page = pdf[page_index]
                pil_image = page.render(scale=2).to_pil()
                text_chunks.append(pytesseract.image_to_string(pil_image))
                if hasattr(page, "close"):
                    page.close()
        finally:
            if hasattr(pdf, "close"):
                pdf.close()
        return "\n".join(text_chunks).strip()


class IngestionService:
    def __init__(
        self,
        config: AppConfig,
        primary_extractor: TextExtractor | None = None,
        fallback_extractor: TextExtractor | None = None,
        ocr_extractor: TextExtractor | None = None,
    ) -> None:
        self.config = config
        self.primary_extractor = primary_extractor or KreuzbergExtractor()
        self.fallback_extractor = fallback_extractor or NativeFallbackExtractor()
        self.ocr_extractor = ocr_extractor or PdfOcrExtractor()

    def ingest(self, source: Path | str) -> IngestionResult:
        path = Path(source)
        warnings: list[str] = []
        extractor_used = ""

        text = ""
        try:
            text = self.primary_extractor.extract(path).strip()
            extractor_used = self.primary_extractor.name
        except ExtractionError as exc:
            warnings.append(str(exc))

        should_try_ocr = (
            path.suffix.lower() == ".pdf"
            and self.config.use_ocr_fallback
            and len(text) < self.config.min_pdf_text_chars_for_ocr
        )
        if should_try_ocr:
            try:
                ocr_text = self.ocr_extractor.extract(path).strip()
            except ExtractionError as exc:
                warnings.append(str(exc))
            else:
                if ocr_text:
                    return IngestionResult(
                        text=ocr_text,
                        ocr_applied=True,
                        extractor_used=self.ocr_extractor.name,
                        warnings=warnings,
                    )

        if text:
            return IngestionResult(
                text=text,
                ocr_applied=False,
                extractor_used=extractor_used or self.primary_extractor.name,
                warnings=warnings,
            )

        try:
            fallback_text = self.fallback_extractor.extract(path).strip()
            return IngestionResult(
                text=fallback_text,
                ocr_applied=False,
                extractor_used=self.fallback_extractor.name,
                warnings=warnings,
            )
        except ExtractionError as exc:
            warnings.append(str(exc))
            return IngestionResult(
                text="",
                ocr_applied=False,
                extractor_used="none",
                warnings=warnings,
            )
