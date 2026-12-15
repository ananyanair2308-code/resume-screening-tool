"""Automated tests for the AI Resume Screening & Job Matching System."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

try:
    import pymupdf as fitz
except ImportError:  # pragma: no cover
    import fitz

try:
    import httpx2 as httpx_client
except ImportError:  # pragma: no cover
    import httpx as httpx_client
import openpyxl
import pandas as pd
import pytest
from openai import APIConnectionError, AuthenticationError, RateLimitError

from ai_analyzer import (
    AIAuthenticationError,
    AIConfigurationError,
    AIConnectionError,
    AIRateLimitError,
    AIResponseError,
    CandidateEvaluation,
    evaluate_resumes,
    evaluate_resumes_demo,
    get_openai_config,
    parse_evaluation_response,
)
from results_export import (
    COMPARISON_COLUMNS,
    GoogleSheetsConfigError,
    build_comparison_dataframe,
    export_to_csv_bytes,
    export_to_excel_bytes,
    export_to_google_sheets,
)
from resume_parser import (
    ParsedResume,
    ResumeExtractionError,
    ResumeValidationError,
    extract_job_description_from_txt,
    parse_uploaded_resumes,
    validate_job_description,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DATA_DIR = PROJECT_ROOT / "sample_data"


class FakeUploadedFile:
    """Minimal in-memory stand-in for Streamlit's UploadedFile."""

    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._buffer = BytesIO(data)
        self.size = len(data)

    def getvalue(self) -> bytes:
        return self._buffer.getvalue()

    def read(self) -> bytes:
        return self._buffer.read()

    def seek(self, offset: int) -> int:
        return self._buffer.seek(offset)


def _create_pdf_bytes(text: str) -> bytes:
    """Create a valid in-memory PDF containing the supplied text."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_mock_openai_client(responses_by_substring: dict[str, dict]) -> MagicMock:
    """Build a mock OpenAI client returning deterministic JSON per resume prompt."""
    client = MagicMock()

    def _create(**kwargs):
        user_prompt = kwargs["messages"][1]["content"]
        selected_payload = None
        for key, payload in responses_by_substring.items():
            if key in user_prompt:
                selected_payload = payload
                break
        if selected_payload is None:
            selected_payload = {
                "candidate_name": "Not specified",
                "criteria_scores": {
                    "required_skills_match": 50,
                    "relevant_experience": 50,
                    "educational_qualifications": 50,
                    "job_role_relevance": 50,
                    "additional_relevant_skills": 50,
                },
                "match_score": 50,
                "reasons": [
                    "Partial overlap with Python requirements.",
                    "Limited evidence of Streamlit or PDF parsing.",
                    "Education details not specified in resume.",
                ],
                "matching_skills": ["Python"],
                "missing_skills": ["PyMuPDF"],
                "relevant_experience_summary": "Not specified",
                "overall_assessment": "Partial match with missing details.",
            }
        message = SimpleNamespace(content=json.dumps(selected_payload))
        choice = SimpleNamespace(message=message)
        return SimpleNamespace(choices=[choice])

    client.chat.completions.create.side_effect = _create
    return client


def test_parse_three_resumes_mixed_pdf_and_txt() -> None:
    """Three resumes (PDF + TXT) should parse cleanly in memory."""
    resume_1 = FakeUploadedFile(
        "priya.txt", (SAMPLE_DATA_DIR / "sample_resume.txt").read_bytes()
    )
    resume_2_pdf = FakeUploadedFile(
        "marcus.pdf",
        _create_pdf_bytes((SAMPLE_DATA_DIR / "sample_resume_2.txt").read_text(encoding="utf-8")),
    )
    resume_3 = FakeUploadedFile(
        "elena.txt", (SAMPLE_DATA_DIR / "sample_resume_3.txt").read_bytes()
    )

    parsed = parse_uploaded_resumes([resume_1, resume_2_pdf, resume_3])
    assert len(parsed) == 3
    assert parsed[0].file_type == "TXT"
    assert parsed[1].file_type == "PDF"
    assert "Priya Nair" in parsed[0].text
    assert "Marcus Chen" in parsed[1].text
    assert "Elena Morales" in parsed[2].text


def test_parse_five_sample_resumes() -> None:
    """Five sample resumes should pass validation and extract text."""
    filenames = [
        "sample_resume.txt",
        "sample_resume_2.txt",
        "sample_resume_3.txt",
        "sample_resume_4.txt",
        "sample_resume_5_missing_info.txt",
    ]
    uploads = [
        FakeUploadedFile(name, (SAMPLE_DATA_DIR / name).read_bytes())
        for name in filenames
    ]
    parsed = parse_uploaded_resumes(uploads)
    assert len(parsed) == 5
    assert all(item.text for item in parsed)


@pytest.mark.parametrize("count", [0, 1, 2, 6])
def test_resume_count_validation_errors(count: int) -> None:
    """Fewer than 3 or more than 5 resumes must raise ResumeValidationError."""
    uploads = [
        FakeUploadedFile(f"candidate_{i}.txt", b"Python Developer")
        for i in range(count)
    ]
    with pytest.raises(ResumeValidationError):
        parse_uploaded_resumes(uploads)


def test_invalid_resume_formats_and_corrupt_files() -> None:
    """Invalid extensions, corrupt PDFs, empty files, and binary TXT files must fail cleanly."""
    valid_a = FakeUploadedFile("a.txt", b"Python Engineer")
    valid_b = FakeUploadedFile("b.txt", b"Backend Developer")

    # Unsupported extension (.docx)
    with pytest.raises(ResumeValidationError, match="Unsupported file format"):
        parse_uploaded_resumes([valid_a, valid_b, FakeUploadedFile("c.docx", b"content")])

    # Empty TXT file
    with pytest.raises(ResumeValidationError, match="empty"):
        parse_uploaded_resumes([valid_a, valid_b, FakeUploadedFile("empty.txt", b"   \n")])

    # Binary content in TXT
    with pytest.raises(ResumeValidationError, match="binary"):
        parse_uploaded_resumes([valid_a, valid_b, FakeUploadedFile("bin.txt", b"\x00\x01\x02")])

    # Invalid PDF header
    with pytest.raises(ResumeValidationError, match="not a valid PDF"):
        parse_uploaded_resumes([valid_a, valid_b, FakeUploadedFile("fake.pdf", b"not a pdf")])

    # Corrupted PDF body after %PDF header
    with pytest.raises(ResumeExtractionError, match="Failed to extract text"):
        parse_uploaded_resumes(
            [valid_a, valid_b, FakeUploadedFile("corrupt.pdf", b"%PDF-1.4\ncorrupt")]
        )


def test_job_description_validation_and_txt_upload() -> None:
    """Empty job descriptions fail; valid TXT job descriptions load cleanly."""
    with pytest.raises(ResumeValidationError, match="empty"):
        validate_job_description("   \n\t  ")

    jd_bytes = (SAMPLE_DATA_DIR / "sample_job_description.txt").read_bytes()
    jd_file = FakeUploadedFile("jd.txt", jd_bytes)
    extracted = extract_job_description_from_txt(jd_file)
    assert "Senior Python & AI Application Engineer" in validate_job_description(extracted)

    with pytest.raises(ResumeValidationError, match="TXT"):
        extract_job_description_from_txt(FakeUploadedFile("jd.pdf", b"%PDF-1.4"))

    with pytest.raises(ResumeValidationError, match="empty"):
        extract_job_description_from_txt(FakeUploadedFile("empty_jd.txt", b""))


def test_missing_or_placeholder_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing or placeholder OPENAI_API_KEY must raise AIConfigurationError."""
    monkeypatch.setattr("ai_analyzer.load_dotenv", lambda **kwargs: False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(AIConfigurationError, match="missing"):
        get_openai_config()

    monkeypatch.setenv("OPENAI_API_KEY", "your_openai_api_key_here")
    with pytest.raises(AIConfigurationError, match="missing"):
        get_openai_config()


def test_load_env_from_explicit_project_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """get_openai_config should load OPENAI_API_KEY from the configured project-root .env."""
    env_file = tmp_path / ".env"
    env_file.write_text("OPENAI_API_KEY=sk-test-project-root-key\nOPENAI_MODEL=gpt-4o-mini\n", encoding="utf-8")

    monkeypatch.setattr("ai_analyzer.ENV_FILE_PATH", env_file)
    monkeypatch.setattr("ai_analyzer.PROJECT_ROOT", tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    api_key, model = get_openai_config()
    assert api_key == "sk-test-project-root-key"
    assert model == "gpt-4o-mini"


def test_real_ai_mode_never_falls_back_silently_to_demo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real AI Mode must raise AIConfigurationError when key is missing, not return demo results."""
    monkeypatch.setattr("ai_analyzer.load_dotenv", lambda **kwargs: False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    dummy_resume = ParsedResume(filename="a.txt", file_type="TXT", text="Python developer")
    with pytest.raises(AIConfigurationError, match="OPENAI_API_KEY"):
        evaluate_resumes([dummy_resume], "Python Developer JD")


def test_demo_mode_five_resumes_without_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Demo Mode works without an API key, yields distinct scores, 3 reasons, and clear labels."""
    monkeypatch.setattr("ai_analyzer.load_dotenv", lambda **kwargs: False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    uploads = [
        FakeUploadedFile("priya.pdf", _create_pdf_bytes((SAMPLE_DATA_DIR / "sample_resume.txt").read_text(encoding="utf-8"))),
        FakeUploadedFile("marcus.pdf", _create_pdf_bytes((SAMPLE_DATA_DIR / "sample_resume_2.txt").read_text(encoding="utf-8"))),
        FakeUploadedFile("elena.pdf", _create_pdf_bytes((SAMPLE_DATA_DIR / "sample_resume_3.txt").read_text(encoding="utf-8"))),
        FakeUploadedFile("arjun.pdf", _create_pdf_bytes((SAMPLE_DATA_DIR / "sample_resume_4.txt").read_text(encoding="utf-8"))),
        FakeUploadedFile("missing.pdf", _create_pdf_bytes((SAMPLE_DATA_DIR / "sample_resume_5_missing_info.txt").read_text(encoding="utf-8"))),
    ]
    resumes = parse_uploaded_resumes(uploads)
    jd = (SAMPLE_DATA_DIR / "sample_job_description.txt").read_text(encoding="utf-8")

    progress_calls: list[tuple[int, int, str]] = []
    results = evaluate_resumes_demo(
        resumes=resumes,
        job_description=jd,
        progress_callback=lambda cur, tot, fn: progress_calls.append((cur, tot, fn)),
    )

    assert len(results) == 5
    assert len(progress_calls) == 5
    scores = [item.match_score for item in results]
    assert scores == sorted(scores, reverse=True)
    assert len(set(scores)) >= 4  # Different resumes receive different scores

    for item in results:
        assert item.is_demo is True
        assert 0 <= item.match_score <= 100
        assert len(item.reasons) == 3
        assert all(isinstance(r, str) and r.strip() for r in item.reasons)
        assert "Simulated Demo Result" in item.overall_assessment

    # Verify comparison table and Excel/CSV export work on Demo Mode results
    df = build_comparison_dataframe(results)
    assert list(df.columns) == COMPARISON_COLUMNS
    assert len(df) == 5

    csv_bytes = export_to_csv_bytes(results)
    assert b"Simulated Demo Result" in csv_bytes

    excel_bytes = export_to_excel_bytes(results)
    wb = openpyxl.load_workbook(BytesIO(excel_bytes))
    assert "Demo Mode" in str(wb["Summary"].cell(row=1, column=2).value)


def test_evaluate_resumes_across_different_jds_and_missing_info() -> None:
    """Test 5 resumes, missing info handling, weighted scoring, and 3 reasons per candidate."""
    resumes = parse_uploaded_resumes(
        [
            FakeUploadedFile(name, (SAMPLE_DATA_DIR / name).read_bytes())
            for name in [
                "sample_resume.txt",
                "sample_resume_2.txt",
                "sample_resume_3.txt",
                "sample_resume_4.txt",
                "sample_resume_5_missing_info.txt",
            ]
        ]
    )

    mock_client = _make_mock_openai_client(
        {
            "Priya Nair": {
                "candidate_name": "Priya Nair",
                "criteria_scores": {
                    "required_skills_match": 95,
                    "relevant_experience": 90,
                    "educational_qualifications": 90,
                    "job_role_relevance": 95,
                    "additional_relevant_skills": 90,
                },
                "match_score": 92,
                "reasons": [
                    "5.5 years of Python and OpenAI API experience aligns directly with requirements.",
                    "Built Streamlit and PyMuPDF document screening tools with OpenPyXL export.",
                    "Holds a B.Tech in Computer Science and AWS/Docker production experience.",
                ],
                "matching_skills": ["Python", "OpenAI API", "Streamlit", "PyMuPDF", "Pandas"],
                "missing_skills": ["None identified"],
                "relevant_experience_summary": "5.5 years building Python/LLM apps and Streamlit tools.",
                "overall_assessment": "Strong technical and domain match for the role.",
            },
            "Marcus Chen": {
                "candidate_name": "Marcus Chen",
                "criteria_scores": {
                    "required_skills_match": 55,
                    "relevant_experience": 60,
                    "educational_qualifications": 80,
                    "job_role_relevance": 50,
                    "additional_relevant_skills": 40,
                },
                "match_score": 58,
                "reasons": [
                    "Demonstrates Python, Pandas, OpenPyXL, and pytest skills.",
                    "Lacks stated OpenAI API, Streamlit, and PyMuPDF experience.",
                    "Background leans toward BI/data analysis rather than LLM engineering.",
                ],
                "matching_skills": ["Python", "Pandas", "OpenPyXL", "pytest"],
                "missing_skills": ["OpenAI API", "Streamlit", "PyMuPDF"],
                "relevant_experience_summary": "3 years in Python ETL and BI reporting.",
                "overall_assessment": "Moderate match suited more to data analysis roles.",
            },
            "Elena Morales": {
                "candidate_name": "Elena Morales",
                "criteria_scores": {
                    "required_skills_match": 10,
                    "relevant_experience": 10,
                    "educational_qualifications": 40,
                    "job_role_relevance": 15,
                    "additional_relevant_skills": 10,
                },
                "match_score": 15,
                "reasons": [
                    "No Python, OpenAI API, or backend engineering skills listed.",
                    "Experience is exclusively in brand and graphic design.",
                    "Education is in Graphic Design rather than software engineering.",
                ],
                "matching_skills": ["Not specified"],
                "missing_skills": ["Python", "OpenAI API", "Streamlit", "PyMuPDF", "Pandas"],
                "relevant_experience_summary": "6 years in graphic and brand design; no software roles.",
                "overall_assessment": "Low technical match for a Python & AI engineering role.",
            },
            "Arjun Verma": {
                "candidate_name": "Arjun Verma",
                "criteria_scores": {
                    "required_skills_match": 80,
                    "relevant_experience": 80,
                    "educational_qualifications": 85,
                    "job_role_relevance": 80,
                    "additional_relevant_skills": 70,
                },
                "match_score": 80,
                "reasons": [
                    "4 years of Python backend experience with FastAPI, PyMuPDF, and Pandas.",
                    "Has prototype experience with OpenAI Chat Completions API and pytest.",
                    "Missing explicit Streamlit and Google Sheets API experience.",
                ],
                "matching_skills": ["Python", "FastAPI", "PyMuPDF", "Pandas", "pytest", "Docker"],
                "missing_skills": ["Streamlit", "Google Sheets API"],
                "relevant_experience_summary": "4 years in Python backend and PDF extraction services.",
                "overall_assessment": "Strong backend candidate with minor frontend/Streamlit gap.",
            },
            "Experienced Python developer focused on scripting": {
                "candidate_name": "Not specified",
                "criteria_scores": {
                    "required_skills_match": 65,
                    "relevant_experience": 40,
                    "educational_qualifications": 0,
                    "job_role_relevance": 60,
                    "additional_relevant_skills": 30,
                },
                "match_score": 45,
                "reasons": [
                    "Lists Python, Streamlit, Pandas, and OpenAI API project experience.",
                    "Years of professional experience and employer history are not specified.",
                    "Educational qualifications and PyMuPDF experience are not specified.",
                ],
                "matching_skills": ["Python", "Streamlit", "Pandas", "OpenAI API"],
                "missing_skills": ["PyMuPDF", "pytest", "Docker"],
                "relevant_experience_summary": "Built a Streamlit/OpenAI ticket summarization dashboard; dates not specified.",
                "overall_assessment": "Moderate skill alignment, though key experience details are missing.",
            },
        }
    )

    jd_1 = (SAMPLE_DATA_DIR / "sample_job_description.txt").read_text(encoding="utf-8")
    progress_calls: list[tuple[int, int, str]] = []
    results = evaluate_resumes(
        resumes=resumes,
        job_description=jd_1,
        client=mock_client,
        model="gpt-4o-mini",
        progress_callback=lambda cur, tot, fn: progress_calls.append((cur, tot, fn)),
    )

    assert len(results) == 5
    assert len(progress_calls) == 5
    # Verify sorted descending by match_score
    scores = [item.match_score for item in results]
    assert scores == sorted(scores, reverse=True)
    # Verify weighted calculation: Priya -> 95*0.35 + 90*0.25 + 90*0.15 + 95*0.15 + 90*0.10 = 92.5 -> 92
    assert results[0].candidate_name == "Priya Nair"
    assert results[0].match_score == 92
    # Verify missing info candidate retains "Not specified"
    missing_info_eval = next(
        item for item in results if item.source_filename == "sample_resume_5_missing_info.txt"
    )
    assert missing_info_eval.candidate_name == "Not specified"
    # Verify all candidates have 0..100 score and exactly 3 reasons
    for item in results:
        assert 0 <= item.match_score <= 100
        assert len(item.reasons) == 3
        assert all(isinstance(r, str) and r.strip() for r in item.reasons)

    # Test with second job description (Data Analyst)
    jd_2 = (SAMPLE_DATA_DIR / "sample_job_description_data_analyst.txt").read_text(encoding="utf-8")
    results_jd2 = evaluate_resumes(resumes[:3], job_description=jd_2, client=mock_client)
    assert len(results_jd2) == 3


def test_ai_response_validation_and_api_errors() -> None:
    """Malformed AI JSON, wrong reason count, and OpenAI SDK exceptions raise clear errors."""
    with pytest.raises(AIResponseError, match="invalid JSON"):
        parse_evaluation_response("{not valid json", "a.txt")

    bad_reasons_json = json.dumps(
        {
            "candidate_name": "Alex",
            "match_score": 70,
            "reasons": ["Only one reason"],
            "matching_skills": ["Python"],
            "missing_skills": [],
            "relevant_experience_summary": "3 years",
            "overall_assessment": "Good",
        }
    )
    with pytest.raises(AIResponseError, match="exactly 3"):
        parse_evaluation_response(bad_reasons_json, "a.txt")

    dummy_resume = ParsedResume(filename="a.txt", file_type="TXT", text="Python developer")
    dummy_request = httpx_client.Request("POST", "https://api.openai.com/v1/chat/completions")
    dummy_response_401 = httpx_client.Response(status_code=401, request=dummy_request)
    dummy_response_429 = httpx_client.Response(status_code=429, request=dummy_request)

    client = MagicMock()
    client.chat.completions.create.side_effect = AuthenticationError(
        "bad key", response=dummy_response_401, body=None
    )
    with pytest.raises(AIAuthenticationError):
        evaluate_resumes([dummy_resume], "Python JD", client=client)

    client.chat.completions.create.side_effect = RateLimitError(
        "rate limit", response=dummy_response_429, body=None
    )
    with pytest.raises(AIRateLimitError):
        evaluate_resumes([dummy_resume], "Python JD", client=client)

    client.chat.completions.create.side_effect = APIConnectionError(request=dummy_request)
    with pytest.raises(AIConnectionError):
        evaluate_resumes([dummy_resume], "Python JD", client=client)


def test_comparison_table_and_exports() -> None:
    """Comparison DataFrame, CSV, and Excel exports contain expected columns and formatting."""
    sample_evals = [
        CandidateEvaluation(
            source_filename="low.txt",
            candidate_name="Candidate B",
            match_score=42,
            reasons=("Reason B1", "Reason B2", "Reason B3"),
            matching_skills=["Python"],
            missing_skills=["OpenAI API", "Streamlit"],
            relevant_experience_summary="1 year",
            overall_assessment="Early stage match.",
        ),
        CandidateEvaluation(
            source_filename="high.txt",
            candidate_name="Candidate A",
            match_score=88,
            reasons=("Reason A1", "Reason A2", "Reason A3"),
            matching_skills=["Python", "OpenAI API", "Streamlit"],
            missing_skills=["Docker"],
            relevant_experience_summary="5 years",
            overall_assessment="Strong overall match.",
        ),
    ]

    df = build_comparison_dataframe(sample_evals)
    assert list(df.columns) == COMPARISON_COLUMNS
    assert list(df["Candidate"]) == ["Candidate A", "Candidate B"]
    assert list(df["Match Score"]) == [88, 42]

    csv_bytes = export_to_csv_bytes(sample_evals)
    csv_df = pd.read_csv(BytesIO(csv_bytes))
    assert list(csv_df["Candidate"]) == ["Candidate A", "Candidate B"]
    assert "Reason 3" in csv_df.columns

    excel_bytes = export_to_excel_bytes(sample_evals)
    wb = openpyxl.load_workbook(BytesIO(excel_bytes))
    assert "Screening Results" in wb.sheetnames
    assert "Summary" in wb.sheetnames
    ws = wb["Screening Results"]
    assert ws.cell(row=1, column=1).value == "Candidate"
    assert ws.cell(row=2, column=1).value == "Candidate A"
    assert ws.cell(row=2, column=3).value == 88


def test_google_sheets_unconfigured_and_mocked_export(monkeypatch: pytest.MonkeyPatch) -> None:
    """Google Sheets export fails cleanly when unconfigured and uploads only results when mocked."""
    sample_evals = [
        CandidateEvaluation(
            source_filename="cand.txt",
            candidate_name="Candidate A",
            match_score=85,
            reasons=("R1", "R2", "R3"),
            matching_skills=["Python"],
            missing_skills=["Docker"],
            relevant_experience_summary="4 years",
            overall_assessment="Strong match.",
        )
    ]

    monkeypatch.setattr("results_export.load_dotenv", lambda **kwargs: False)
    monkeypatch.delenv("GOOGLE_SHEETS_CREDENTIALS_PATH", raising=False)
    with pytest.raises(GoogleSheetsConfigError, match="not configured"):
        export_to_google_sheets(sample_evals)

    mock_worksheet = MagicMock()
    mock_spreadsheet = MagicMock()
    mock_spreadsheet.sheet1 = mock_worksheet
    mock_spreadsheet.url = "https://docs.google.com/spreadsheets/d/mock-sheet-id"

    mock_client = MagicMock()
    mock_client.create.return_value = mock_spreadsheet
    monkeypatch.setattr("results_export._authorize_gspread", lambda credentials_json_bytes=None: mock_client)

    url, warning = export_to_google_sheets(
        sample_evals,
        spreadsheet_title="Test Screening Sheet",
        share_with_email="hr@example.com",
    )
    assert url == "https://docs.google.com/spreadsheets/d/mock-sheet-id"
    assert warning is None
    mock_client.create.assert_called_once_with("Test Screening Sheet")
    mock_worksheet.update.assert_called_once()
    uploaded_rows = mock_worksheet.update.call_args.args[0]
    assert uploaded_rows[0][0] == "Candidate"
    assert uploaded_rows[1][0] == "Candidate A"
    mock_spreadsheet.share.assert_called_once()


def test_vercel_lightweight_fallbacks_and_fastapi_endpoints(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify pypdf fallback, pandas-free export, and FastAPI endpoints for Vercel."""
    from fastapi import HTTPException, UploadFile
    from api import index as vercel_api

    # 1. Test pypdf PDF extraction fallback when PyMuPDF is absent
    monkeypatch.setattr("resume_parser.fitz", None)
    pdf_bytes = _create_pdf_bytes("Priya Nair\nPython Engineer with FastAPI and OpenAI API.")
    parsed_pdf = parse_uploaded_resumes(
        [
            FakeUploadedFile("r1.pdf", pdf_bytes),
            FakeUploadedFile("r2.txt", b"Marcus Chen\nPython SQL Analyst"),
            FakeUploadedFile("r3.txt", b"Elena Morales\nGraphic Designer"),
        ]
    )
    assert parsed_pdf[0].file_type == "PDF"
    assert "Priya Nair" in parsed_pdf[0].text

    # 2. Test FastAPI /api/status, /api/extract-jd, /api/analyse (Demo Mode + Real AI refusal), and exports
    monkeypatch.setattr("ai_analyzer.load_dotenv", lambda **kwargs: False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    status_payload = vercel_api.get_status()
    assert status_payload["openai_configured"] is False
    assert status_payload["default_mode"] == "Demo Mode"

    jd_upload = UploadFile(
        filename="jd.txt",
        file=BytesIO((SAMPLE_DATA_DIR / "sample_job_description.txt").read_bytes()),
    )
    jd_res = vercel_api.extract_jd(jd_upload)
    assert "Senior Python & AI Application Engineer" in jd_res["text"]

    uploads = [
        UploadFile(filename="r1.pdf", file=BytesIO(pdf_bytes)),
        UploadFile(filename="r2.txt", file=BytesIO((SAMPLE_DATA_DIR / "sample_resume_2.txt").read_bytes())),
        UploadFile(filename="r3.txt", file=BytesIO((SAMPLE_DATA_DIR / "sample_resume_3.txt").read_bytes())),
        UploadFile(filename="r4.txt", file=BytesIO((SAMPLE_DATA_DIR / "sample_resume_4.txt").read_bytes())),
        UploadFile(filename="r5.txt", file=BytesIO((SAMPLE_DATA_DIR / "sample_resume_5_missing_info.txt").read_bytes())),
    ]

    demo_result = vercel_api.analyse_resumes(
        resumes=uploads,
        job_description=jd_res["text"],
        mode="Demo Mode",
    )
    assert demo_result["is_demo"] is True
    assert demo_result["summary"]["total"] == 5
    assert len(demo_result["evaluations"]) == 5
    for ev in demo_result["evaluations"]:
        assert len(ev["reasons"]) == 3

    # Real AI Mode without key must return HTTP 400 (never silent fallback)
    uploads_real = [
        UploadFile(filename=f"c{i}.txt", file=BytesIO(b"Python engineer"))
        for i in range(3)
    ]
    with pytest.raises(HTTPException) as exc_info:
        vercel_api.analyse_resumes(
            resumes=uploads_real,
            job_description=jd_res["text"],
            mode="Real AI Analysis",
        )
    assert exc_info.value.status_code == 400

    # 3. Test CSV and Excel export with pandas disabled (Vercel environment)
    monkeypatch.setattr("results_export.pd", None)
    export_req = vercel_api.ExportRequest(evaluations=demo_result["evaluations"])
    csv_resp = vercel_api.export_csv(export_req)
    assert b"Priya Nair" in csv_resp.body
    excel_resp = vercel_api.export_excel(export_req)
    wb = openpyxl.load_workbook(BytesIO(excel_resp.body))
    assert "Screening Results" in wb.sheetnames
    assert "Demo Mode" in str(wb["Summary"].cell(row=1, column=2).value)
