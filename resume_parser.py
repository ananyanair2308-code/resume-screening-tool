"""Resume parsing and validation utilities.

Extracts text from uploaded PDF and TXT resumes in memory without
persisting candidate files to disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover - compatibility with older PyMuPDF releases
    try:
        import fitz
    except ImportError:
        fitz = None

try:
    from pypdf import PdfReader
except ImportError:  # pragma: no cover
    PdfReader = None

MIN_RESUMES = 3
MAX_RESUMES = 5
SUPPORTED_RESUME_EXTENSIONS = {".pdf", ".txt"}


class ResumeValidationError(ValueError):
    """Raised when uploaded resume count, format, or content is invalid."""


class ResumeExtractionError(RuntimeError):
    """Raised when text cannot be extracted from a resume file."""


@dataclass(frozen=True)
class ParsedResume:
    """In-memory representation of an extracted resume."""

    filename: str
    file_type: str
    text: str


def _read_uploaded_bytes(uploaded_file: Any) -> tuple[str, bytes]:
    """Read filename and raw bytes from a Streamlit UploadedFile or file-like object."""
    filename = getattr(uploaded_file, "name", None)
    if not filename or not isinstance(filename, str):
        raise ResumeValidationError("Each uploaded resume must have a valid filename.")

    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    if hasattr(uploaded_file, "getvalue"):
        raw_bytes = uploaded_file.getvalue()
    elif hasattr(uploaded_file, "read"):
        raw_bytes = uploaded_file.read()
    else:
        raise ResumeValidationError(f"Unsupported file object for '{filename}'.")

    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    if not isinstance(raw_bytes, (bytes, bytearray)):
        raise ResumeValidationError(f"Could not read binary content for '{filename}'.")

    return filename, bytes(raw_bytes)


def validate_resume_count(files: Iterable[Any]) -> list[Any]:
    """Ensure between 3 and 5 resumes are provided."""
    file_list = list(files) if files is not None else []
    count = len(file_list)
    if count < MIN_RESUMES or count > MAX_RESUMES:
        raise ResumeValidationError(
            f"Please upload between {MIN_RESUMES} and {MAX_RESUMES} resumes. "
            f"Currently uploaded: {count}."
        )
    return file_list


def validate_resume_extension(filename: str) -> str:
    """Validate and return the lowercase file extension (.pdf or .txt)."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_RESUME_EXTENSIONS:
        raise ResumeValidationError(
            f"Unsupported file format for '{filename}'. Only PDF and TXT files are allowed."
        )
    return ext


def _decode_plain_text(raw_bytes: bytes, filename: str, label: str) -> str:
    """Decode plain-text bytes using UTF-8 with sensible single-byte fallbacks."""
    if not raw_bytes:
        raise ResumeValidationError(f"{label} '{filename}' is empty.")

    # Reject obvious binary files disguised with a .txt extension.
    if b"\x00" in raw_bytes:
        raise ResumeValidationError(
            f"{label} '{filename}' appears to be binary rather than a valid TXT file."
        )

    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            cleaned = raw_bytes.decode(encoding).strip()
            if not cleaned:
                raise ResumeValidationError(
                    f"{label} '{filename}' contains no readable text."
                )
            return cleaned
        except UnicodeDecodeError:
            continue

    raise ResumeExtractionError(
        f"Could not decode {label.lower()} '{filename}' as readable text."
    )


def _extract_pdf_text(raw_bytes: bytes, filename: str) -> str:
    """Extract text from an in-memory PDF byte buffer using PyMuPDF or pypdf."""
    if not raw_bytes:
        raise ResumeValidationError(f"Resume '{filename}' is empty.")

    if not raw_bytes.lstrip().startswith(b"%PDF"):
        raise ResumeValidationError(
            f"File '{filename}' is not a valid PDF document."
        )

    pages: list[str] = []
    if fitz is not None:
        try:
            with fitz.open(stream=raw_bytes, filetype="pdf") as document:
                if document.is_encrypted:
                    raise ResumeExtractionError(
                        f"PDF '{filename}' is password-protected and cannot be read."
                    )
                pages = [page.get_text("text").strip() for page in document]
        except ResumeExtractionError:
            raise
        except Exception as exc:
            raise ResumeExtractionError(
                f"Failed to extract text from PDF '{filename}': {exc}"
            ) from exc
    elif PdfReader is not None:
        try:
            reader = PdfReader(BytesIO(raw_bytes))
            if reader.is_encrypted:
                raise ResumeExtractionError(
                    f"PDF '{filename}' is password-protected and cannot be read."
                )
            pages = [(page.extract_text() or "").strip() for page in reader.pages]
        except ResumeExtractionError:
            raise
        except Exception as exc:
            raise ResumeExtractionError(
                f"Failed to extract text from PDF '{filename}': {exc}"
            ) from exc
    else:  # pragma: no cover
        raise ResumeExtractionError(
            "No PDF extraction library is installed (PyMuPDF or pypdf)."
        )

    combined = "\n\n".join(page for page in pages if page).strip()
    if not combined:
        raise ResumeExtractionError(
            f"No extractable text found in PDF '{filename}'. "
            "If it is a scanned image PDF, please upload a text-based PDF or TXT file."
        )
    return combined


def parse_resume_bytes(filename: str, raw_bytes: bytes) -> ParsedResume:
    """Validate and extract text from raw in-memory PDF or TXT bytes."""
    ext = validate_resume_extension(filename)

    if ext == ".txt":
        text = _decode_plain_text(raw_bytes, filename, "Resume")
    else:
        text = _extract_pdf_text(raw_bytes, filename)

    return ParsedResume(filename=filename, file_type=ext.lstrip(".").upper(), text=text)


def parse_resume_file(uploaded_file: Any) -> ParsedResume:
    """Validate and extract text from a single PDF or TXT resume file."""
    filename, raw_bytes = _read_uploaded_bytes(uploaded_file)
    return parse_resume_bytes(filename, raw_bytes)


def parse_uploaded_resumes(uploaded_files: Iterable[Any]) -> list[ParsedResume]:
    """Validate count and formats, then extract text from 3 to 5 resumes."""
    files = validate_resume_count(uploaded_files)
    parsed_resumes: list[ParsedResume] = []
    for uploaded_file in files:
        parsed_resumes.append(parse_resume_file(uploaded_file))
    return parsed_resumes


def extract_job_description_from_txt(uploaded_file: Any) -> str:
    """Validate and extract job description text from an uploaded TXT file."""
    filename, raw_bytes = _read_uploaded_bytes(uploaded_file)
    ext = Path(filename).suffix.lower()
    if ext != ".txt":
        raise ResumeValidationError(
            f"Unsupported job description file '{filename}'. Please upload a TXT file."
        )
    return _decode_plain_text(raw_bytes, filename, "Job description file")


def validate_job_description(text: str | None) -> str:
    """Ensure the job description text is non-empty after trimming whitespace."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ResumeValidationError(
            "Job description cannot be empty. Please paste a job description or upload a TXT file."
        )
    return cleaned
