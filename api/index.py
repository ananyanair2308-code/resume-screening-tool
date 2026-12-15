"""FastAPI serverless backend for Vercel deployment of the AI Resume Screening Tool."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel

# Ensure project root modules are importable regardless of working directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ai_analyzer import (  # noqa: E402
    AIAnalyzerError,
    AIAuthenticationError,
    AIConfigurationError,
    AIConnectionError,
    AIRateLimitError,
    AIResponseError,
    CRITERIA_LABELS,
    CandidateEvaluation,
    evaluate_resumes,
    evaluate_resumes_demo,
    get_openai_config,
    is_openai_configured,
    load_project_env,
)
from results_export import (  # noqa: E402
    ExportError,
    GoogleSheetsConfigError,
    export_to_csv_bytes,
    export_to_excel_bytes,
    export_to_google_sheets,
    is_google_sheets_configured,
)
from resume_parser import (  # noqa: E402
    MAX_RESUMES,
    MIN_RESUMES,
    ParsedResume,
    ResumeExtractionError,
    ResumeValidationError,
    extract_job_description_from_txt,
    parse_resume_bytes,
    validate_job_description,
    validate_resume_count,
)

app = FastAPI(title="AI Resume Screening & Job Matching System")


class EvaluationItemPayload(BaseModel):
    source_filename: str
    candidate_name: str
    match_score: int
    reasons: list[str]
    matching_skills: list[str]
    missing_skills: list[str]
    relevant_experience_summary: str
    overall_assessment: str
    criteria_scores: dict[str, int] = {}
    is_demo: bool = False


class ExportRequest(BaseModel):
    evaluations: list[EvaluationItemPayload]


class GoogleSheetsExportRequest(BaseModel):
    evaluations: list[EvaluationItemPayload]
    spreadsheet_title: str | None = None
    share_with_email: str | None = None
    credentials_json: str | None = None


def _to_candidate_evaluations(items: list[EvaluationItemPayload]) -> list[CandidateEvaluation]:
    """Convert validated JSON payloads back into CandidateEvaluation dataclasses."""
    converted: list[CandidateEvaluation] = []
    for item in items:
        reasons_list = (list(item.reasons) + ["Not specified", "Not specified", "Not specified"])[:3]
        converted.append(
            CandidateEvaluation(
                source_filename=item.source_filename,
                candidate_name=item.candidate_name,
                match_score=item.match_score,
                reasons=(reasons_list[0], reasons_list[1], reasons_list[2]),
                matching_skills=item.matching_skills,
                missing_skills=item.missing_skills,
                relevant_experience_summary=item.relevant_experience_summary,
                overall_assessment=item.overall_assessment,
                criteria_scores=item.criteria_scores,
                is_demo=item.is_demo,
            )
        )
    return converted


class _InMemoryFile:
    """Minimal file-like adapter for resume_parser helpers."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    """Return environment configuration status without exposing any secrets."""
    load_project_env()
    openai_ready = is_openai_configured()
    return {
        "openai_configured": openai_ready,
        "google_sheets_configured": is_google_sheets_configured(),
        "default_mode": "Real AI Analysis" if openai_ready else "Demo Mode",
        "min_resumes": MIN_RESUMES,
        "max_resumes": MAX_RESUMES,
        "criteria_labels": CRITERIA_LABELS,
    }


@app.post("/api/extract-jd")
def extract_jd(file: UploadFile = File(...)) -> dict[str, str]:
    """Extract job description text from an uploaded .txt file."""
    file.file.seek(0)
    raw = file.file.read()
    try:
        text = extract_job_description_from_txt(_InMemoryFile(file.filename or "job_description.txt", raw))
    except (ResumeValidationError, ResumeExtractionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"text": text}


@app.post("/api/analyse")
def analyse_resumes(
    resumes: list[UploadFile] = File(default=[]),
    job_description: str = Form(default=""),
    mode: str = Form(default="Demo Mode"),
) -> dict[str, Any]:
    """Validate and analyse 3-5 uploaded resumes in memory against the job description."""
    load_project_env()

    try:
        validated_jd = validate_job_description(job_description)
        validate_resume_count(resumes)
        parsed_resumes: list[ParsedResume] = []
        for upload in resumes:
            upload.file.seek(0)
            raw = upload.file.read()
            parsed_resumes.append(
                parse_resume_bytes(upload.filename or "resume", raw)
            )
    except (ResumeValidationError, ResumeExtractionError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    selected_mode = mode.strip()
    if selected_mode not in ("Real AI Analysis", "Demo Mode"):
        raise HTTPException(
            status_code=400,
            detail="Invalid analysis mode. Choose 'Real AI Analysis' or 'Demo Mode'.",
        )

    try:
        if selected_mode == "Demo Mode":
            evaluations = evaluate_resumes_demo(
                resumes=parsed_resumes,
                job_description=validated_jd,
            )
        else:
            get_openai_config()
            evaluations = evaluate_resumes(
                resumes=parsed_resumes,
                job_description=validated_jd,
            )
    except AIConfigurationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except AIAuthenticationError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc
    except AIRateLimitError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except AIConnectionError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except (AIResponseError, AIAnalyzerError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        parsed_resumes.clear()

    total = len(evaluations)
    avg_score = round(sum(e.match_score for e in evaluations) / total, 1) if total else 0.0
    top = max(evaluations, key=lambda e: e.match_score)

    return {
        "mode": selected_mode,
        "is_demo": any(e.is_demo for e in evaluations),
        "summary": {
            "total": total,
            "average_score": avg_score,
            "top_candidate": {
                "candidate_name": top.candidate_name,
                "match_score": top.match_score,
                "source_filename": top.source_filename,
            },
        },
        "evaluations": [asdict(item) for item in evaluations],
    }


@app.post("/api/export/csv")
def export_csv(payload: ExportRequest) -> Response:
    """Download evaluation results as a UTF-8 BOM CSV file."""
    evaluations = _to_candidate_evaluations(payload.evaluations)
    try:
        data = export_to_csv_bytes(evaluations)
    except ExportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=data,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": 'attachment; filename="resume_screening_results.csv"'},
    )


@app.post("/api/export/excel")
def export_excel(payload: ExportRequest) -> Response:
    """Download evaluation results as a formatted Excel (.xlsx) workbook."""
    evaluations = _to_candidate_evaluations(payload.evaluations)
    try:
        data = export_to_excel_bytes(evaluations)
    except ExportError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return Response(
        content=data,
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        headers={"Content-Disposition": 'attachment; filename="resume_screening_results.xlsx"'},
    )


@app.post("/api/export/gsheets")
def export_gsheets(payload: GoogleSheetsExportRequest) -> dict[str, Any]:
    """Optional Google Sheets export (evaluation results only, never raw resumes)."""
    evaluations = _to_candidate_evaluations(payload.evaluations)
    cred_bytes = (
        payload.credentials_json.encode("utf-8")
        if payload.credentials_json and payload.credentials_json.strip()
        else None
    )
    try:
        url, warning = export_to_google_sheets(
            evaluations=evaluations,
            spreadsheet_title=payload.spreadsheet_title,
            credentials_json_bytes=cred_bytes,
            share_with_email=payload.share_with_email,
        )
    except GoogleSheetsConfigError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ExportError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return {"url": url, "warning": warning}


@app.get("/")
def serve_root() -> Response:
    """Serve public/index.html when accessed directly via FastAPI/uvicorn."""
    index_path = PROJECT_ROOT / "public" / "index.html"
    if index_path.is_file():
        return FileResponse(index_path)
    return Response(content="AI Resume Screening API is running.", media_type="text/plain")
