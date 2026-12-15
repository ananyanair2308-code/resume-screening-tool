"""Export utilities for candidate screening results (CSV, Excel, and optional Google Sheets).

Exports evaluation summaries only; raw candidate resumes are never exported or stored.
"""

from __future__ import annotations

import csv
import json
import os
from datetime import datetime, timezone
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any, Sequence

try:
    import pandas as pd
except ImportError:  # pragma: no cover - optional on lightweight serverless deployments
    pd = None
from dotenv import load_dotenv
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from ai_analyzer import CandidateEvaluation

COMPARISON_COLUMNS = [
    "Candidate",
    "Match Score",
    "Matching Skills",
    "Missing Skills",
    "Reason 1",
    "Reason 2",
    "Reason 3",
    "Assessment",
]

EXPORT_COLUMNS = [
    "Candidate",
    "Source File",
    "Match Score",
    "Matching Skills",
    "Missing Skills",
    "Reason 1",
    "Reason 2",
    "Reason 3",
    "Relevant Experience",
    "Assessment",
]


class ExportError(RuntimeError):
    """Raised when exporting results fails."""


class GoogleSheetsConfigError(ExportError):
    """Raised when Google Sheets credentials are missing or invalid."""


def _sort_evaluations(evaluations: Sequence[CandidateEvaluation]) -> list[CandidateEvaluation]:
    """Return evaluations sorted by highest match score first."""
    return sorted(evaluations, key=lambda item: item.match_score, reverse=True)


def build_comparison_dataframe(evaluations: Sequence[CandidateEvaluation]) -> pd.DataFrame:
    """Build the comparison table DataFrame used in the dashboard."""
    sorted_evals = _sort_evaluations(evaluations)
    rows = [
        {
            "Candidate": item.candidate_name,
            "Match Score": item.match_score,
            "Matching Skills": ", ".join(item.matching_skills),
            "Missing Skills": ", ".join(item.missing_skills),
            "Reason 1": item.reasons[0],
            "Reason 2": item.reasons[1],
            "Reason 3": item.reasons[2],
            "Assessment": item.overall_assessment,
        }
        for item in sorted_evals
    ]
    return pd.DataFrame(rows, columns=COMPARISON_COLUMNS)


def _build_export_rows(evaluations: Sequence[CandidateEvaluation]) -> list[dict[str, Any]]:
    """Build ordered export row dictionaries without requiring pandas."""
    sorted_evals = _sort_evaluations(evaluations)
    return [
        {
            "Candidate": item.candidate_name,
            "Source File": item.source_filename,
            "Match Score": item.match_score,
            "Matching Skills": ", ".join(item.matching_skills),
            "Missing Skills": ", ".join(item.missing_skills),
            "Reason 1": item.reasons[0],
            "Reason 2": item.reasons[1],
            "Reason 3": item.reasons[2],
            "Relevant Experience": item.relevant_experience_summary,
            "Assessment": item.overall_assessment,
        }
        for item in sorted_evals
    ]


def build_export_dataframe(evaluations: Sequence[CandidateEvaluation]) -> Any:
    """Build the full DataFrame used for CSV, Excel, and Google Sheets export."""
    if pd is None:
        raise ExportError("pandas is required to build a DataFrame.")
    return pd.DataFrame(_build_export_rows(evaluations), columns=EXPORT_COLUMNS)


def export_to_csv_bytes(evaluations: Sequence[CandidateEvaluation]) -> bytes:
    """Serialize candidate evaluation results as UTF-8 BOM CSV bytes."""
    if not evaluations:
        raise ExportError("There are no evaluation results to export.")
    rows = _build_export_rows(evaluations)
    text_buffer = StringIO()
    writer = csv.writer(text_buffer)
    writer.writerow(EXPORT_COLUMNS)
    for row in rows:
        writer.writerow([row[col] for col in EXPORT_COLUMNS])
    return text_buffer.getvalue().encode("utf-8-sig")


def _score_fill(score: int) -> PatternFill:
    """Return a subtle tier-based background fill for a candidate match score."""
    if score >= 75:
        return PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    if score >= 50:
        return PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid")
    return PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")


def export_to_excel_bytes(evaluations: Sequence[CandidateEvaluation]) -> bytes:
    """Create a formatted Excel (.xlsx) workbook in memory from evaluation results."""
    if not evaluations:
        raise ExportError("There are no evaluation results to export.")

    rows = _build_export_rows(evaluations)
    workbook = Workbook()

    # Sheet 1: Detailed candidate comparison results
    sheet = workbook.active
    sheet.title = "Screening Results"

    header_fill = PatternFill(start_color="1E3A5F", end_color="1E3A5F", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Calibri", size=10, color="1F2937")
    bold_font = Font(name="Calibri", size=10, bold=True, color="111827")
    thin_side = Side(style="thin", color="D1D5DB")
    cell_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

    headers = list(EXPORT_COLUMNS)
    sheet.append(headers)
    sheet.row_dimensions[1].height = 28

    for col_idx in range(1, len(headers) + 1):
        cell = sheet.cell(row=1, column=col_idx)
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border = cell_border

    score_col_idx = headers.index("Match Score") + 1

    for row_idx, row_dict in enumerate(rows, start=2):
        row_values = [row_dict[col] for col in headers]
        sheet.append(row_values)
        for col_idx, value in enumerate(row_values, start=1):
            cell = sheet.cell(row=row_idx, column=col_idx)
            cell.border = cell_border
            if col_idx == score_col_idx:
                cell.font = bold_font
                cell.fill = _score_fill(int(value))
                cell.number_format = "0"
                cell.alignment = Alignment(horizontal="center", vertical="top")
            else:
                cell.font = body_font
                cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)

    # Set clean, readable column widths capped so long text wraps neatly.
    preferred_widths = {
        "Candidate": 22,
        "Source File": 22,
        "Match Score": 14,
        "Matching Skills": 30,
        "Missing Skills": 30,
        "Reason 1": 36,
        "Reason 2": 36,
        "Reason 3": 36,
        "Relevant Experience": 38,
        "Assessment": 42,
    }
    for col_idx, header in enumerate(headers, start=1):
        column_letter = get_column_letter(col_idx)
        max_len = max(
            [len(str(header))] + [len(str(row[header])) for row in rows]
        )
        width = min(max(max_len + 4, 14), preferred_widths.get(header, 36))
        sheet.column_dimensions[column_letter].width = width

    sheet.freeze_panes = "A2"

    # Sheet 2: Screening summary metadata (no raw resume content)
    summary_sheet = workbook.create_sheet(title="Summary")
    sorted_evals = _sort_evaluations(evaluations)
    avg_score = round(sum(e.match_score for e in sorted_evals) / len(sorted_evals), 1)
    top_candidate = sorted_evals[0]

    summary_rows = [
        (
            "Evaluation Mode",
            "Demo Mode (Simulated Results — Not Real AI)"
            if any(e.is_demo for e in sorted_evals)
            else "Real AI Analysis (OpenAI)",
        ),
        ("Report Generated (UTC)", datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")),
        ("Candidates Analysed", len(sorted_evals)),
        ("Average Match Score", avg_score),
        ("Highest-Scoring Candidate", f"{top_candidate.candidate_name} ({top_candidate.match_score}/100)"),
        (
            "Confidentiality & Decision Notice",
            "Candidate evaluation data is confidential. AI scores are decision-support "
            "indicators only and not automatic hiring decisions.",
        ),
    ]
    for r_idx, (label, val) in enumerate(summary_rows, start=1):
        label_cell = summary_sheet.cell(row=r_idx, column=1, value=label)
        val_cell = summary_sheet.cell(row=r_idx, column=2, value=val)
        label_cell.font = bold_font
        val_cell.font = body_font
        label_cell.border = cell_border
        val_cell.border = cell_border
        val_cell.alignment = Alignment(wrap_text=True, vertical="top")

    summary_sheet.column_dimensions["A"].width = 30
    summary_sheet.column_dimensions["B"].width = 65

    buffer = BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def get_google_credentials_path() -> str | None:
    """Return configured GOOGLE_SHEETS_CREDENTIALS_PATH if set and non-empty."""
    env_path = Path(__file__).resolve().parent / ".env"
    if env_path.is_file():
        load_dotenv(dotenv_path=env_path, override=True)
    else:
        load_dotenv(override=False)
    path = (os.getenv("GOOGLE_SHEETS_CREDENTIALS_PATH") or "").strip()
    return path or None


def is_google_sheets_configured() -> bool:
    """Return True if a credentials file path is configured and exists on disk."""
    cred_path = get_google_credentials_path()
    return bool(cred_path and Path(cred_path).is_file())


def _authorize_gspread(credentials_json_bytes: bytes | None = None) -> Any:
    """Authorize a gspread client from in-memory JSON bytes or configured file path."""
    try:
        import gspread
    except ImportError as exc:
        raise ExportError(
            "Google Sheets libraries (gspread) are not installed. "
            "Run 'pip install -r requirements.txt' to enable Google Sheets export."
        ) from exc

    if credentials_json_bytes is not None:
        try:
            cred_info = json.loads(credentials_json_bytes.decode("utf-8"))
        except Exception as exc:
            raise GoogleSheetsConfigError(
                "Uploaded Google Service Account file is not valid UTF-8 JSON."
            ) from exc

        if not isinstance(cred_info, dict) or "client_email" not in cred_info:
            raise GoogleSheetsConfigError(
                "Uploaded JSON does not appear to be a valid Google Service Account key."
            )
        try:
            return gspread.service_account_from_dict(cred_info)
        except Exception as exc:
            raise GoogleSheetsConfigError(
                f"Failed to authenticate using uploaded service account credentials: {exc}"
            ) from exc

    cred_path = get_google_credentials_path()
    if not cred_path:
        raise GoogleSheetsConfigError(
            "Google Sheets credentials are not configured. Upload a service account JSON key "
            "or set GOOGLE_SHEETS_CREDENTIALS_PATH in your .env file."
        )

    if not Path(cred_path).is_file():
        raise GoogleSheetsConfigError(
            f"Google Sheets credentials file was not found at '{cred_path}'."
        )

    try:
        return gspread.service_account(filename=cred_path)
    except Exception as exc:
        raise GoogleSheetsConfigError(
            f"Failed to authenticate with Google Service Account file: {exc}"
        ) from exc


def export_to_google_sheets(
    evaluations: Sequence[CandidateEvaluation],
    spreadsheet_title: str | None = None,
    credentials_json_bytes: bytes | None = None,
    share_with_email: str | None = None,
) -> tuple[str, str | None]:
    """Create a Google Spreadsheet with evaluation results (never raw resumes).

    Returns (spreadsheet_url, optional_warning_message).
    """
    if not evaluations:
        raise ExportError("There are no evaluation results to export.")

    client = _authorize_gspread(credentials_json_bytes=credentials_json_bytes)
    export_rows = _build_export_rows(evaluations)

    title = (spreadsheet_title or "").strip()
    if not title:
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        title = f"AI Resume Screening Results - {timestamp}"

    try:
        spreadsheet = client.create(title)
        worksheet = spreadsheet.sheet1
        worksheet.update_title("Screening Results")
        rows = [list(EXPORT_COLUMNS)] + [
            [row[col] for col in EXPORT_COLUMNS] for row in export_rows
        ]
        worksheet.update(rows, value_input_option="USER_ENTERED")
    except ExportError:
        raise
    except Exception as exc:
        raise ExportError(
            f"Failed to create or populate Google Sheet: {exc}"
        ) from exc

    warning: str | None = None
    email = (share_with_email or "").strip()
    if email:
        try:
            spreadsheet.share(email, perm_type="user", role="writer", notify=True)
        except Exception as exc:
            warning = (
                f"Spreadsheet created, but could not share with '{email}': {exc}"
            )

    return spreadsheet.url, warning
