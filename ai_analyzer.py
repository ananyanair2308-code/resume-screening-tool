"""OpenAI-powered resume evaluation against a job description.

Each candidate resume is evaluated independently using a transparent,
weighted scoring rubric and strict fairness/evidence instructions.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    RateLimitError,
)

from resume_parser import ParsedResume

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"

EVALUATION_WEIGHTS: dict[str, float] = {
    "required_skills_match": 0.35,
    "relevant_experience": 0.25,
    "educational_qualifications": 0.15,
    "job_role_relevance": 0.15,
    "additional_relevant_skills": 0.10,
}

CRITERIA_LABELS: dict[str, str] = {
    "required_skills_match": "Required Skills Match (35%)",
    "relevant_experience": "Relevant Experience (25%)",
    "educational_qualifications": "Educational Qualifications (15%)",
    "job_role_relevance": "Job Role Relevance (15%)",
    "additional_relevant_skills": "Additional Relevant Skills (10%)",
}

_PLACEHOLDER_KEYS = {
    "",
    "your_openai_api_key_here",
    "your-api-key-here",
    "sk-your-key-here",
}

SYSTEM_PROMPT = """You are a rigorous, fair, and objective HR technical screening assistant.
Your task is to evaluate ONE candidate resume independently against a provided job description.

Use the following weighted evaluation criteria (each scored 0 to 100):
1. Required Skills Match (35% weight)
2. Relevant Experience (25% weight)
3. Educational Qualifications (15% weight)
4. Job Role Relevance (15% weight)
5. Additional Relevant Skills (10% weight)

STRICT EVALUATION RULES:
- Base all assessments strictly on information explicitly present in the resume and job description.
- Never invent, assume, or extrapolate candidate qualifications, skills, certifications, or experience.
- If any information (such as candidate name, education, or experience) is unavailable in the resume, mark it as "Not specified".
- Give credit only for demonstrated or clearly stated qualifications.
- Do NOT evaluate candidates based on age, gender, religion, caste, race, ethnicity, nationality, disability, photographs, marital status, or any other protected characteristics.
- Do NOT penalise career gaps automatically.
- Do NOT treat this AI score as an automatic hiring decision; provide objective decision-support analysis.
- Keep scoring transparent and consistent across candidates.
- Provide EXACTLY three concise, evidence-based reasons explaining the score. Each reason must cite concrete evidence or gaps observed in the resume relative to the job description.

Respond ONLY with a valid JSON object matching this exact schema:
{
  "candidate_name": "Full name if clearly stated in resume, otherwise 'Not specified'",
  "criteria_scores": {
    "required_skills_match": 0,
    "relevant_experience": 0,
    "educational_qualifications": 0,
    "job_role_relevance": 0,
    "additional_relevant_skills": 0
  },
  "match_score": 0,
  "reasons": [
    "Reason 1 grounded in resume evidence",
    "Reason 2 grounded in resume evidence",
    "Reason 3 grounded in resume evidence"
  ],
  "matching_skills": ["Skill 1", "Skill 2"],
  "missing_skills": ["Missing or unverified required skill 1"],
  "relevant_experience_summary": "Concise factual summary of relevant experience, or 'Not specified'",
  "overall_assessment": "Concise, objective summary assessment (2-3 sentences)"
}
"""


class AIAnalyzerError(RuntimeError):
    """Base exception for AI resume evaluation errors."""


class AIConfigurationError(AIAnalyzerError):
    """Raised when the OpenAI API key or configuration is missing/invalid."""


class AIAuthenticationError(AIAnalyzerError):
    """Raised when OpenAI rejects the configured API key."""


class AIRateLimitError(AIAnalyzerError):
    """Raised when OpenAI rate limits or quota limits are hit."""


class AIConnectionError(AIAnalyzerError):
    """Raised when the OpenAI API cannot be reached."""


class AIResponseError(AIAnalyzerError):
    """Raised when the AI returns malformed or incomplete evaluation data."""


@dataclass(frozen=True)
class CandidateEvaluation:
    """Structured evaluation result for a single candidate."""

    source_filename: str
    candidate_name: str
    match_score: int
    reasons: tuple[str, str, str]
    matching_skills: list[str]
    missing_skills: list[str]
    relevant_experience_summary: str
    overall_assessment: str
    criteria_scores: dict[str, int] = field(default_factory=dict)
    is_demo: bool = False


def load_project_env() -> bool:
    """Load environment variables from the project root .env file."""
    if ENV_FILE_PATH.is_file():
        return bool(load_dotenv(dotenv_path=ENV_FILE_PATH, override=True))
    return bool(load_dotenv(override=False))


def get_openai_config() -> tuple[str, str]:
    """Load and validate OpenAI API key and model name from environment variables."""
    load_project_env()
    api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    model = (os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL).strip() or DEFAULT_OPENAI_MODEL

    if not api_key or api_key.lower() in _PLACEHOLDER_KEYS:
        raise AIConfigurationError(
            "OpenAI API key is missing or not configured. "
            f"Please create '{ENV_FILE_PATH.name}' in the project root ({PROJECT_ROOT}) "
            "with OPENAI_API_KEY=your-api-key, or switch to Demo Mode in the sidebar."
        )

    return api_key, model


def is_openai_configured() -> bool:
    """Return True if a non-placeholder OPENAI_API_KEY is present in the environment."""
    try:
        get_openai_config()
        return True
    except AIConfigurationError:
        return False


def _coerce_score(value: Any, field_name: str) -> int:
    """Validate and round a numeric score into the inclusive 0..100 integer range."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AIResponseError(f"Invalid score value for '{field_name}': expected a number.")
    if value < 0 or value > 100:
        raise AIResponseError(
            f"Score for '{field_name}' must be between 0 and 100 (received {value})."
        )
    return int(round(value))


def _normalize_string(value: Any, default: str = "Not specified") -> str:
    """Convert a scalar field to a clean non-empty string."""
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else default
    return default


def _normalize_string_list(value: Any, empty_fallback: list[str]) -> list[str]:
    """Normalize a JSON array of strings, removing blanks and duplicates while keeping order."""
    if not isinstance(value, list):
        return list(empty_fallback)

    seen: set[str] = set()
    cleaned_items: list[str] = []
    for item in value:
        if isinstance(item, str):
            text = item.strip()
            key = text.lower()
            if text and key not in seen:
                seen.add(key)
                cleaned_items.append(text)

    return cleaned_items if cleaned_items else list(empty_fallback)


def parse_evaluation_response(raw_json: str, source_filename: str) -> CandidateEvaluation:
    """Parse and strictly validate the JSON payload returned by OpenAI."""
    if not raw_json or not raw_json.strip():
        raise AIResponseError(f"Empty AI response received while evaluating '{source_filename}'.")

    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise AIResponseError(
            f"AI returned invalid JSON while evaluating '{source_filename}'."
        ) from exc

    if not isinstance(payload, dict):
        raise AIResponseError(
            f"AI response for '{source_filename}' must be a JSON object."
        )

    raw_criteria = payload.get("criteria_scores")
    criteria_scores: dict[str, int] = {}
    if isinstance(raw_criteria, dict) and all(k in raw_criteria for k in EVALUATION_WEIGHTS):
        for criterion in EVALUATION_WEIGHTS:
            criteria_scores[criterion] = _coerce_score(raw_criteria[criterion], criterion)
        weighted_score = sum(
            criteria_scores[criterion] * weight
            for criterion, weight in EVALUATION_WEIGHTS.items()
        )
        match_score = int(round(weighted_score))
    elif "match_score" in payload:
        match_score = _coerce_score(payload["match_score"], "match_score")
    else:
        raise AIResponseError(
            f"AI response for '{source_filename}' is missing score fields."
        )

    raw_reasons = payload.get("reasons")
    if not isinstance(raw_reasons, list):
        raise AIResponseError(
            f"AI response for '{source_filename}' must contain a list of 3 reasons."
        )

    cleaned_reasons = [r.strip() for r in raw_reasons if isinstance(r, str) and r.strip()]
    if len(cleaned_reasons) != 3:
        raise AIResponseError(
            f"AI response for '{source_filename}' must include exactly 3 non-empty reasons "
            f"(received {len(cleaned_reasons)})."
        )

    candidate_name = _normalize_string(payload.get("candidate_name"), default="Not specified")
    matching_skills = _normalize_string_list(
        payload.get("matching_skills"),
        empty_fallback=["Not specified"],
    )
    missing_skills = _normalize_string_list(
        payload.get("missing_skills"),
        empty_fallback=["None identified"],
    )
    relevant_experience_summary = _normalize_string(
        payload.get("relevant_experience_summary"),
        default="Not specified",
    )
    overall_assessment = _normalize_string(
        payload.get("overall_assessment"),
        default="Not specified",
    )

    return CandidateEvaluation(
        source_filename=source_filename,
        candidate_name=candidate_name,
        match_score=match_score,
        reasons=(cleaned_reasons[0], cleaned_reasons[1], cleaned_reasons[2]),
        matching_skills=matching_skills,
        missing_skills=missing_skills,
        relevant_experience_summary=relevant_experience_summary,
        overall_assessment=overall_assessment,
        criteria_scores=criteria_scores,
    )


def _build_user_prompt(resume: ParsedResume, job_description: str) -> str:
    """Create the evaluation prompt for a single candidate resume."""
    return (
        "Evaluate the following candidate resume against the job description.\n\n"
        "=== JOB DESCRIPTION ===\n"
        f"{job_description.strip()}\n\n"
        "=== CANDIDATE RESUME ===\n"
        f"{resume.text.strip()}\n"
    )


def evaluate_single_resume(
    resume: ParsedResume,
    job_description: str,
    client: OpenAI | None = None,
    model: str | None = None,
) -> CandidateEvaluation:
    """Send one resume and job description to OpenAI and return a validated evaluation."""
    if client is None:
        api_key, configured_model = get_openai_config()
        client = OpenAI(api_key=api_key, timeout=60.0)
        selected_model = model or configured_model
    else:
        selected_model = model or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL

    try:
        response = client.chat.completions.create(
            model=selected_model,
            temperature=0.0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": _build_user_prompt(resume, job_description)},
            ],
        )
    except AuthenticationError as exc:
        raise AIAuthenticationError(
            "OpenAI authentication failed. Please check that OPENAI_API_KEY in your .env file is valid."
        ) from exc
    except RateLimitError as exc:
        raise AIRateLimitError(
            "OpenAI API rate limit or quota exceeded. Please wait a moment or check your billing quota."
        ) from exc
    except (APIConnectionError, APITimeoutError) as exc:
        raise AIConnectionError(
            "Could not connect to the OpenAI API. Please verify your internet connection and try again."
        ) from exc
    except BadRequestError as exc:
        detail = getattr(exc, "message", str(exc))
        raise AIAnalyzerError(
            f"OpenAI rejected the evaluation request for '{resume.filename}': {detail}"
        ) from exc
    except APIError as exc:
        raise AIAnalyzerError(
            f"OpenAI service error while analysing '{resume.filename}'. Please try again."
        ) from exc

    choices = getattr(response, "choices", None) or []
    if not choices or not getattr(choices[0], "message", None):
        raise AIResponseError(
            f"OpenAI returned no completion choices for '{resume.filename}'."
        )

    raw_content = choices[0].message.content or ""
    return parse_evaluation_response(raw_content, source_filename=resume.filename)


def evaluate_resumes(
    resumes: Sequence[ParsedResume],
    job_description: str,
    client: OpenAI | None = None,
    model: str | None = None,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[CandidateEvaluation]:
    """Evaluate all parsed resumes independently and sort by highest match score."""
    if not resumes:
        raise AIAnalyzerError("No parsed resumes were provided for evaluation.")

    if client is None:
        api_key, configured_model = get_openai_config()
        client = OpenAI(api_key=api_key, timeout=60.0)
        selected_model = model or configured_model
    else:
        selected_model = model or os.getenv("OPENAI_MODEL") or DEFAULT_OPENAI_MODEL

    evaluations: list[CandidateEvaluation] = []
    total = len(resumes)

    for index, resume in enumerate(resumes, start=1):
        if progress_callback is not None:
            progress_callback(index, total, resume.filename)
        evaluation = evaluate_single_resume(
            resume=resume,
            job_description=job_description,
            client=client,
            model=selected_model,
        )
        evaluations.append(evaluation)

    evaluations.sort(key=lambda item: item.match_score, reverse=True)
    return evaluations


_DEMO_SKILL_CATALOG: tuple[str, ...] = (
    "Python",
    "OpenAI API",
    "LLM",
    "Streamlit",
    "FastAPI",
    "Django",
    "Flask",
    "PyMuPDF",
    "pdfplumber",
    "Pandas",
    "NumPy",
    "OpenPyXL",
    "pytest",
    "Git",
    "REST API",
    "SQL",
    "PostgreSQL",
    "MySQL",
    "Docker",
    "AWS",
    "GCP",
    "Azure",
    "Google Sheets API",
    "gspread",
    "Prompt Engineering",
    "Power BI",
    "Tableau",
    "Looker",
    "Excel",
    "A/B Testing",
    "Machine Learning",
    "JavaScript",
    "TypeScript",
    "React",
)

_NON_NAME_PREFIXES = {
    "resume",
    "curriculum",
    "summary",
    "professional",
    "technical",
    "profile",
    "objective",
    "skills",
    "experience",
    "education",
    "contact",
    "email",
    "phone",
}


def _extract_demo_candidate_name(resume_text: str) -> str:
    """Heuristically infer a candidate name from the top lines of a resume for Demo Mode."""
    for raw_line in resume_text.splitlines()[:5]:
        line = raw_line.strip()
        if not line or ":" in line or "@" in line or "|" in line or len(line) > 50:
            continue
        words = line.split()
        if 2 <= len(words) <= 4 and all(w.replace(".", "").isalpha() for w in words):
            first_word = words[0].lower().rstrip(".")
            if first_word not in _NON_NAME_PREFIXES:
                return line
    return "Not specified"


def _extract_jd_target_skills(job_description: str) -> list[str]:
    """Identify target skills mentioned in the job description."""
    jd_lower = job_description.lower()
    matched = [skill for skill in _DEMO_SKILL_CATALOG if skill.lower() in jd_lower]
    if matched:
        return matched
    # Fallback to significant capitalized or alphanumeric keywords in the JD.
    tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9+#.-]{2,}\b", job_description)
    stopwords = {
        "and", "the", "for", "with", "that", "this", "from", "will", "have",
        "are", "job", "role", "title", "experience", "skills", "required",
        "qualifications", "responsibilities", "overview", "location", "remote",
        "full", "time", "strong", "ability", "working", "using", "build",
    }
    seen: set[str] = set()
    extracted: list[str] = []
    for token in tokens:
        key = token.lower()
        if key not in stopwords and key not in seen:
            seen.add(key)
            extracted.append(token)
        if len(extracted) >= 8:
            break
    return extracted or ["Python", "Communication", "Problem Solving"]


def _evaluate_single_resume_demo(
    resume: ParsedResume,
    job_description: str,
) -> CandidateEvaluation:
    """Produce a deterministic, clearly labelled simulated evaluation for Demo Mode."""
    resume_lower = resume.text.lower()
    jd_lower = job_description.lower()
    candidate_name = _extract_demo_candidate_name(resume.text)

    target_skills = _extract_jd_target_skills(job_description)
    matching_skills = [s for s in target_skills if s.lower() in resume_lower]
    missing_skills = [s for s in target_skills if s.lower() not in resume_lower]

    # Also detect extra catalog skills present in the resume beyond JD skills.
    extra_skills = [
        s for s in _DEMO_SKILL_CATALOG
        if s.lower() in resume_lower and s not in matching_skills
    ]

    skill_ratio = len(matching_skills) / max(len(target_skills), 1)
    required_skills_score = min(98, max(8, int(round(skill_ratio * 95))))

    years_matches = [float(m) for m in re.findall(r"(\d+(?:\.\d+)?)\+?\s*years?", resume_lower)]
    max_years = max(years_matches) if years_matches else 0.0
    has_experience_section = any(
        term in resume_lower for term in ("experience", "engineer", "developer", "analyst", "worked")
    )
    if max_years > 0:
        experience_score = min(96, int(round(35 + min(max_years, 6.0) * 10 + skill_ratio * 15)))
        exp_summary = (
            f"Simulated summary: Mentions approximately {max_years:g} year(s) of experience "
            f"with {len(matching_skills)} target skill match(es)."
        )
    elif has_experience_section:
        experience_score = min(75, int(round(30 + skill_ratio * 40)))
        exp_summary = (
            "Simulated summary: Relevant work or project items detected, but total years "
            "of experience are not specified."
        )
    else:
        experience_score = 15
        exp_summary = "Not specified"

    edu_terms = (
        "b.tech", "b.e.", "b.s.", "b.sc", "bachelor", "master", "m.tech",
        "m.s.", "mba", "phd", "university", "institute", "college", "degree",
    )
    has_education = any(term in resume_lower for term in edu_terms)
    tech_edu_terms = (
        "computer science", "software engineering", "information technology",
        "data science", "statistics", "mathematics", "engineering",
    )
    if has_education and any(term in resume_lower for term in tech_edu_terms):
        education_score = 90
        edu_note = "Technical/quantitative degree details detected in the resume."
    elif has_education:
        education_score = 45
        edu_note = "Formal education detected, though alignment with the target field appears partial."
    else:
        education_score = 10
        edu_note = "Educational qualifications are not specified in the resume."

    jd_role_words = {
        w for w in re.findall(r"\b[a-z]{4,}\b", jd_lower)
        if w in {"python", "engineer", "developer", "backend", "analyst", "data", "openai", "streamlit", "design", "designer"}
    }
    role_hits = sum(1 for w in jd_role_words if w in resume_lower)
    role_ratio = role_hits / max(len(jd_role_words), 1)
    role_score = min(95, max(12, int(round(role_ratio * 92))))

    additional_score = min(92, max(10, int(round(len(extra_skills) * 18 + skill_ratio * 20))))

    criteria_scores = {
        "required_skills_match": required_skills_score,
        "relevant_experience": experience_score,
        "educational_qualifications": education_score,
        "job_role_relevance": role_score,
        "additional_relevant_skills": additional_score,
    }
    weighted_score = sum(
        criteria_scores[criterion] * weight
        for criterion, weight in EVALUATION_WEIGHTS.items()
    )
    match_score = int(round(weighted_score))

    matched_preview = ", ".join(matching_skills[:4]) if matching_skills else "none of the primary JD keywords"
    missing_preview = ", ".join(missing_skills[:4]) if missing_skills else "none of the checked JD keywords"

    reasons = (
        f"[Demo Simulation] Matched {len(matching_skills)} of {len(target_skills)} target "
        f"job description terms ({matched_preview}).",
        f"[Demo Simulation] Key missing or unverified terms relative to the job description: {missing_preview}.",
        f"[Demo Simulation] {edu_note} (Experience signal: {experience_score}/100).",
    )

    overall_assessment = (
        f"[Simulated Demo Result — Not Real AI] Overall simulated score of {match_score}/100 "
        f"based on keyword, experience, and education heuristics for '{resume.filename}'."
    )

    return CandidateEvaluation(
        source_filename=resume.filename,
        candidate_name=candidate_name,
        match_score=match_score,
        reasons=reasons,
        matching_skills=matching_skills or ["Not specified"],
        missing_skills=missing_skills or ["None identified"],
        relevant_experience_summary=exp_summary,
        overall_assessment=overall_assessment,
        criteria_scores=criteria_scores,
        is_demo=True,
    )


def evaluate_resumes_demo(
    resumes: Sequence[ParsedResume],
    job_description: str,
    progress_callback: Callable[[int, int, str], None] | None = None,
) -> list[CandidateEvaluation]:
    """Run clearly labelled simulated evaluations without calling the OpenAI API."""
    if not resumes:
        raise AIAnalyzerError("No parsed resumes were provided for Demo Mode evaluation.")

    evaluations: list[CandidateEvaluation] = []
    total = len(resumes)

    for index, resume in enumerate(resumes, start=1):
        if progress_callback is not None:
            progress_callback(index, total, resume.filename)
        evaluations.append(_evaluate_single_resume_demo(resume, job_description))

    evaluations.sort(key=lambda item: item.match_score, reverse=True)
    return evaluations
