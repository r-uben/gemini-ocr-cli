"""Utility functions for Gemini OCR CLI."""

import logging
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
from ocr_output_contract import iter_input_files, resolve_output_root

logger = logging.getLogger(__name__)

# Supported file extensions
SUPPORTED_IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".tiff", ".tif"}
SUPPORTED_DOCUMENTS = {".pdf"}
SUPPORTED_EXTENSIONS = SUPPORTED_IMAGES | SUPPORTED_DOCUMENTS


_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Google Gemini / AI Studio API keys
    (re.compile(r"AIza[0-9A-Za-z_-]{20,}"), "[REDACTED]"),
    # Query parameters like ?key=... or &api_key=...
    (re.compile(r"([?&](?:api_?)?key=)[^&\s'\"`]+", re.IGNORECASE), r"\1[REDACTED]"),
    # HTTP headers like x-goog-api-key: ... or Authorization: Bearer ...
    (re.compile(r"(x-goog-api-key\s*[:=]\s*)[^\s,;'\"`]+", re.IGNORECASE), r"\1[REDACTED]"),
    (
        re.compile(r"(Authorization\s*[:=]\s*Bearer\s+)[^\s,;'\"`]+", re.IGNORECASE),
        r"\1[REDACTED]",
    ),
    # Env / key-value forms: GEMINI_API_KEY=..., api_key=...
    (
        re.compile(
            r"((?:GEMINI|GOOGLE)_API_KEY\s*[:=]\s*|(?:\bapi[_-]?key|\bapikey)\s*[:=]\s*)"
            r"(?:\"[^\"]*\"|'[^']*'|[^\s,;]+)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
)


def redact_secrets(text: str, extra_secrets: Iterable[str] = ()) -> str:
    """Scrub API keys and credential-bearing headers/URLs from ``text``."""
    if not text:
        return text
    result = text
    for pattern, repl in _SECRET_PATTERNS:
        result = pattern.sub(repl, result)

    candidates = set(extra_secrets)
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        val = os.environ.get(env_name, "")
        if val:
            candidates.add(val)

    for secret in sorted((s for s in candidates if s), key=len, reverse=True):
        result = result.replace(secret, "[REDACTED]")
    return result


def format_error(exc: Exception, extra_secrets: Iterable[str] = ()) -> str:
    """Format an exception into a single-line, redacted, actionable error message."""
    code = getattr(exc, "code", None)
    if isinstance(code, int) and not isinstance(code, bool):
        status = getattr(exc, "status", None)
        message = getattr(exc, "message", None)
        prefix = f"HTTP {code} {status}" if status else f"HTTP {code}"
        detail = message if isinstance(message, str) and message.strip() else str(exc)
        raw = f"{prefix}: {detail}" if detail else prefix
    else:
        msg = str(exc).strip()
        raw = msg if msg else type(exc).__name__
        if isinstance(exc, TimeoutError) and "time" not in raw.lower():
            raw = f"TimeoutError: {raw}"

    single_line = re.sub(r"\s+", " ", raw).strip()
    return redact_secrets(single_line, extra_secrets)


def setup_logging(level: str = "INFO", verbose: bool = False) -> None:
    """Configure logging for the application."""
    log_level = logging.DEBUG if verbose else getattr(logging, level.upper(), logging.INFO)
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.getLogger("gemini_ocr").setLevel(log_level)
    # Never dump raw HTTP headers (which carry x-goog-api-key) via httpcore.
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    if not verbose:
        logging.getLogger("httpx").setLevel(logging.WARNING)
        logging.getLogger("google_genai").setLevel(logging.WARNING)


def is_supported_file(file_path: Path) -> bool:
    """Check if file type is supported."""
    return file_path.suffix.lower() in SUPPORTED_EXTENSIONS


def is_image_file(file_path: Path) -> bool:
    """Check if file is an image."""
    return file_path.suffix.lower() in SUPPORTED_IMAGES


def is_pdf_file(file_path: Path) -> bool:
    """Check if file is a PDF."""
    return file_path.suffix.lower() in SUPPORTED_DOCUMENTS


def get_supported_files(directory: Path, output_root: Path) -> list[Path]:
    """Get all supported input files under ``directory``, excluding outputs.

    Delegates discovery to the shared contract's :func:`iter_input_files`, which
    recurses ``directory`` and prunes anything at or under the RESOLVED
    ``output_root`` (so the engine never re-ingests its own ``.md``/figure
    outputs). Critically, the exclusion targets the *resolved output path* — never
    a path component that merely happens to be named ``ocr`` — so inputs under a
    user's own ``.../toolkits/ocr/...`` tree are still processed.

    Callers MUST resolve the output root FIRST (via
    :func:`ocr_output_contract.resolve_output_root`) and pass it in.
    """
    return list(iter_input_files(directory, output_root, SUPPORTED_EXTENSIONS))


def sanitize_filename(filename: str, max_length: int | None = 200) -> str:
    """Sanitize filename for safe filesystem usage."""
    # Strip null bytes and leading dots (prevent hidden files / path tricks)
    sanitized = filename.replace("\x00", "")
    sanitized = re.sub(r'[<>:"/\\|?*]', "_", sanitized)
    sanitized = re.sub(r"\s+", "_", sanitized)
    sanitized = re.sub(r"_+", "_", sanitized)
    sanitized = sanitized.strip("_.")
    if max_length and len(sanitized) > max_length:
        sanitized = sanitized[:max_length]
    return sanitized or "unnamed"


def format_file_size(size_bytes: int | float) -> str:
    """Format file size in human-readable format."""
    size = float(size_bytes)
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"


def determine_output_path(
    input_path: Path,
    output_path: Path | None = None,
) -> Path:
    """Determine and create the output root directory (canon: ``<parent>/ocr/``).

    Thin wrapper over :func:`ocr_output_contract.resolve_output_root` that also
    creates the directory. Output-shape logic lives in the shared contract
    package; this helper exists for backward-compatible callers.
    """
    base_output = Path(resolve_output_root(input_path, output_path))
    base_output.mkdir(parents=True, exist_ok=True)
    return base_output


def extract_pdf_images(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract embedded images from PDF."""
    doc = fitz.open(pdf_path)
    extracted = []

    for page_idx in range(len(doc)):
        page = doc[page_idx]
        image_list = page.get_images()

        for img_idx, img_info in enumerate(image_list):
            xref = img_info[0]
            try:
                base_image = doc.extract_image(xref)
                extracted.append(
                    {
                        "page": page_idx + 1,
                        "index": img_idx + 1,
                        "data": base_image["image"],
                        "ext": base_image["ext"],
                        "width": base_image.get("width"),
                        "height": base_image.get("height"),
                    }
                )
            except Exception as e:
                logger.warning(f"Failed to extract image {img_idx} from page {page_idx}: {e}")

    doc.close()
    return extracted


def get_pdf_page_count(pdf_path: Path) -> int:
    """Get page count of a PDF without fully loading it."""
    doc = fitz.open(pdf_path)
    count = len(doc)
    doc.close()
    return count
