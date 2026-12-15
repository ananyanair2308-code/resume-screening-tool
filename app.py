"""Streamlit web application for the AI Resume Screening & Job Matching System."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ai_analyzer import (
    AIAnalyzerError,
    CRITERIA_LABELS,
    CandidateEvaluation,
    ENV_FILE_PATH,
    evaluate_resumes,
    evaluate_resumes_demo,
    get_openai_config,
    is_openai_configured,
    load_project_env,
)
from results_export import (
    ExportError,
    build_comparison_dataframe,
    export_to_csv_bytes,
    export_to_excel_bytes,
    export_to_google_sheets,
    is_google_sheets_configured,
)
from resume_parser import (
    MAX_RESUMES,
    MIN_RESUMES,
    ResumeExtractionError,
    ResumeValidationError,
    extract_job_description_from_txt,
    parse_uploaded_resumes,
    validate_job_description,
    validate_resume_extension,
)

st.set_page_config(
    page_title="AI Resume Screening & Job Matching System",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .main-header {
        background: linear-gradient(135deg, #0F2942 0%, #1E4976 100%);
        color: #FFFFFF;
        padding: 1.5rem 1.75rem;
        border-radius: 12px;
        margin-bottom: 1.25rem;
    }
    .main-header h1 {
        color: #FFFFFF;
        font-size: 1.85rem;
        margin: 0 0 0.35rem 0;
        font-weight: 700;
    }
    .main-header p {
        color: #DCE8F5;
        margin: 0;
        font-size: 0.96rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-top: 4px solid #1E4976;
        border-radius: 10px;
        padding: 1rem 1.2rem;
    }
    .metric-label {
        color: #475569;
        font-size: 0.85rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    .metric-value {
        color: #0F172A;
        font-size: 1.55rem;
        font-weight: 700;
        margin-top: 0.25rem;
    }
    .metric-sub {
        color: #64748B;
        font-size: 0.85rem;
        margin-top: 0.15rem;
    }
    .score-badge {
        display: inline-block;
        padding: 0.3rem 0.75rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.9rem;
    }
    .score-high {
        background-color: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
    }
    .score-mid {
        background-color: #FEF3C7;
        color: #92400E;
        border: 1px solid #FDE68A;
    }
    .score-low {
        background-color: #FEE2E2;
        color: #991B1B;
        border: 1px solid #FCA5A5;
    }
    .privacy-box {
        background-color: #F1F5F9;
        border-left: 4px solid #1E4976;
        padding: 0.85rem 1rem;
        border-radius: 6px;
        font-size: 0.88rem;
        color: #334155;
    }
</style>
"""


def _score_tier(score: int) -> tuple[str, str]:
    """Return (label, css_class) for a 0-100 match score."""
    if score >= 75:
        return "Strong Match", "score-high"
    if score >= 50:
        return "Moderate Match", "score-mid"
    return "Low Match", "score-low"


def _style_match_score(value: object) -> str:
    """Apply background and text colors to Match Score cells in the comparison table."""
    try:
        score = float(value)
    except (TypeError, ValueError):
        return ""
    if score >= 75:
        return "background-color: #DCFCE7; color: #166534; font-weight: 700;"
    if score >= 50:
        return "background-color: #FEF3C7; color: #92400E; font-weight: 700;"
    return "background-color: #FEE2E2; color: #991B1B; font-weight: 700;"


def _apply_score_styling(df: pd.DataFrame) -> pd.io.formats.style.Styler:
    """Style the Match Score column using Pandas Styler across Pandas versions."""
    styler = df.style
    if hasattr(styler, "map"):
        return styler.map(_style_match_score, subset=["Match Score"])
    return styler.applymap(_style_match_score, subset=["Match Score"])


def _init_session_state() -> None:
    """Initialize persistent Streamlit session state keys."""
    if "evaluations" not in st.session_state:
        st.session_state["evaluations"] = []
    if "job_description_text" not in st.session_state:
        st.session_state["job_description_text"] = ""
    if "last_jd_file_key" not in st.session_state:
        st.session_state["last_jd_file_key"] = None
    if "analysis_mode" not in st.session_state:
        st.session_state["analysis_mode"] = (
            "Real AI Analysis" if is_openai_configured() else "Demo Mode"
        )


def _render_sidebar() -> str:
    """Render sidebar mode selector, rubric, environment status, and confidentiality notice."""
    with st.sidebar:
        st.header("Screening Overview")

        st.subheader("Analysis Mode")
        analysis_mode = st.radio(
            "Select evaluation mode",
            options=["Real AI Analysis", "Demo Mode"],
            key="analysis_mode",
            help=(
                "Real AI Analysis uses your OpenAI API key from .env. "
                "Demo Mode generates clearly labelled simulated results without an API key."
            ),
        )
        if analysis_mode == "Demo Mode":
            st.info(
                "Demo Mode uses simulated local evaluations for testing. "
                "Results are clearly labelled as simulated and are not genuine AI scores."
            )

        st.subheader("Weighted Scoring Rubric")
        rubric_df = pd.DataFrame(
            [
                {"Criterion": "Required Skills Match", "Weight": "35%"},
                {"Criterion": "Relevant Experience", "Weight": "25%"},
                {"Criterion": "Educational Qualifications", "Weight": "15%"},
                {"Criterion": "Job Role Relevance", "Weight": "15%"},
                {"Criterion": "Additional Relevant Skills", "Weight": "10%"},
                {"Criterion": "Total", "Weight": "100%"},
            ]
        )
        st.dataframe(rubric_df, hide_index=True, width="stretch")

        st.subheader("System Status")
        if is_openai_configured():
            st.success("OpenAI API Key: Configured")
        else:
            st.warning("OpenAI API Key: Not configured (.env)")
            st.caption(
                f"To use Real AI Analysis, create `{ENV_FILE_PATH}` with "
                "`OPENAI_API_KEY=your-key` and re-run."
            )

        if is_google_sheets_configured():
            st.success("Google Sheets (.env): Configured")
        else:
            st.info("Google Sheets: Optional (not configured in .env)")

        st.subheader("Score Legend")
        st.markdown(
            "- **75 – 100**: Strong Match\n"
            "- **50 – 74**: Moderate Match\n"
            "- **0 – 49**: Low Match"
        )

        st.subheader("Privacy & Fairness")
        st.markdown(
            '<div class="privacy-box">'
            "<strong>Confidentiality Notice:</strong> Candidate resumes contain sensitive "
            "personal information. Uploaded resumes are processed temporarily in memory only, "
            "never permanently saved to disk, and never uploaded to Google Sheets."
            "</div>",
            unsafe_allow_html=True,
        )

    return analysis_mode


def _render_upload_section() -> tuple[list, bool]:
    """Render Section A: Upload Resumes and validate file count and formats."""
    st.subheader("Section A: Upload Resumes")
    st.caption(
        f"Upload between {MIN_RESUMES} and {MAX_RESUMES} candidate resumes in PDF or TXT format."
    )

    uploaded_resumes = st.file_uploader(
        "Select 3–5 Candidate Resumes (PDF or TXT)",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        key="resume_uploader",
    )

    files = list(uploaded_resumes) if uploaded_resumes else []
    is_valid = False

    if files:
        file_rows = []
        format_errors = []
        for uploaded_file in files:
            size_kb = round(getattr(uploaded_file, "size", 0) / 1024, 1)
            try:
                ext = validate_resume_extension(uploaded_file.name).lstrip(".").upper()
            except ResumeValidationError as exc:
                ext = "INVALID"
                format_errors.append(str(exc))
            file_rows.append(
                {
                    "Filename": uploaded_file.name,
                    "Format": ext,
                    "Size (KB)": size_kb,
                }
            )

        st.dataframe(pd.DataFrame(file_rows), hide_index=True, width="stretch")

        for err in format_errors:
            st.error(err)

        if len(files) < MIN_RESUMES or len(files) > MAX_RESUMES:
            st.error(
                f"Invalid number of resumes: {len(files)} uploaded. "
                f"Please upload between {MIN_RESUMES} and {MAX_RESUMES} resumes."
            )
        elif not format_errors:
            st.success(f"{len(files)} resumes ready for analysis.")
            is_valid = True
    else:
        st.info(f"No resumes uploaded yet. Upload {MIN_RESUMES} to {MAX_RESUMES} PDF or TXT files.")

    return files, is_valid


def _render_job_description_section() -> str:
    """Render Section B: Job Description input (paste or TXT upload)."""
    st.subheader("Section B: Job Description")
    st.caption("Paste the target job description below or upload a TXT file.")

    jd_file = st.file_uploader(
        "Optional: Upload Job Description (.txt)",
        type=["txt"],
        accept_multiple_files=False,
        key="jd_uploader",
    )

    if jd_file is not None:
        file_key = f"{jd_file.name}:{getattr(jd_file, 'size', 0)}"
        if st.session_state["last_jd_file_key"] != file_key:
            try:
                extracted_jd = extract_job_description_from_txt(jd_file)
                st.session_state["job_description_text"] = extracted_jd
                st.session_state["last_jd_file_key"] = file_key
                st.success(f"Loaded job description from '{jd_file.name}'.")
            except (ResumeValidationError, ResumeExtractionError) as exc:
                st.error(str(exc))
    else:
        st.session_state["last_jd_file_key"] = None

    jd_text = st.text_area(
        "Job Description Text",
        key="job_description_text",
        height=240,
        placeholder="Paste the job title, required skills, responsibilities, and qualifications here...",
    )
    return jd_text


def _render_results_dashboard(evaluations: list[CandidateEvaluation]) -> None:
    """Render comparison metrics, comparison table, candidate deep-dive, and exports."""
    st.divider()
    st.header("Screening Results Dashboard")

    if any(item.is_demo for item in evaluations):
        st.warning(
            "**Demo Mode — Simulated Evaluation Results:** No OpenAI API call was made. "
            "These scores, skills, and reasons are simulated for workflow demonstration only "
            "and must not be treated as genuine AI candidate evaluations."
        )

    total_candidates = len(evaluations)
    avg_score = round(sum(item.match_score for item in evaluations) / total_candidates, 1)
    top_candidate = max(evaluations, key=lambda item: item.match_score)

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-label">Highest-Scoring Candidate</div>'
            f'<div class="metric-value">{top_candidate.candidate_name}</div>'
            f'<div class="metric-sub">Match Score: {top_candidate.match_score} / 100 '
            f'({top_candidate.source_filename})</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-label">Average Match Score</div>'
            f'<div class="metric-value">{avg_score} / 100</div>'
            f'<div class="metric-sub">Across all evaluated candidates</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="metric-card">'
            f'<div class="metric-label">Total Candidates Analysed</div>'
            f'<div class="metric-value">{total_candidates}</div>'
            f'<div class="metric-sub">Sorted highest to lowest score</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.write("")
    st.subheader("Candidate Comparison Table")
    st.caption(
        "Candidates are sorted from highest to lowest Match Score. "
        "Green (75–100): Strong Match | Amber (50–74): Moderate Match | Red (0–49): Low Match."
    )

    comparison_df = build_comparison_dataframe(evaluations)
    styled_df = _apply_score_styling(comparison_df)
    st.dataframe(
        styled_df,
        hide_index=True,
        width="stretch",
        column_config={
            "Match Score": st.column_config.NumberColumn("Match Score", format="%d / 100"),
        },
    )

    # Detailed Candidate View
    st.subheader("Detailed Candidate View")
    option_labels = [
        f"{idx + 1}. {item.candidate_name} — {item.match_score}/100 ({item.source_filename})"
        for idx, item in enumerate(evaluations)
    ]
    selected_label = st.selectbox(
        "Select a candidate to inspect their full AI evaluation",
        options=option_labels,
    )
    selected_index = option_labels.index(selected_label)
    selected = evaluations[selected_index]

    tier_label, tier_class = _score_tier(selected.match_score)
    detail_col1, detail_col2 = st.columns([2, 1])

    with detail_col1:
        st.markdown(f"### {selected.candidate_name}")
        mode_tag = "Simulated Demo Result" if selected.is_demo else "OpenAI AI Evaluation"
        st.caption(f"Source File: `{selected.source_filename}` | Mode: **{mode_tag}**")
        st.markdown(
            f'<span class="score-badge {tier_class}">'
            f"Match Score: {selected.match_score}/100 — {tier_label}"
            f"</span>",
            unsafe_allow_html=True,
        )
        st.write("")
        st.markdown("**Overall Assessment**")
        st.write(selected.overall_assessment)

        st.markdown("**Relevant Experience Summary**")
        st.write(selected.relevant_experience_summary)

        st.markdown("**Three Evidence-Based Reasons**")
        for idx, reason in enumerate(selected.reasons, start=1):
            st.markdown(f"{idx}. {reason}")

    with detail_col2:
        st.markdown("**Matching Skills**")
        st.write(", ".join(selected.matching_skills))

        st.markdown("**Missing or Unverified Required Skills**")
        st.write(", ".join(selected.missing_skills))

        if selected.criteria_scores:
            st.markdown("**Weighted Criteria Breakdown**")
            criteria_rows = [
                {
                    "Criterion": CRITERIA_LABELS[key],
                    "Score": f"{selected.criteria_scores[key]}/100",
                }
                for key in CRITERIA_LABELS
                if key in selected.criteria_scores
            ]
            st.dataframe(pd.DataFrame(criteria_rows), hide_index=True, width="stretch")

    st.info(
        "Decision-Support Notice: AI evaluations are intended to assist human reviewers and "
        "must not be treated as an automatic hiring or rejection decision."
    )

    # Export Section
    st.subheader("Export Results")
    exp_col1, exp_col2 = st.columns(2)

    try:
        csv_bytes = export_to_csv_bytes(evaluations)
        excel_bytes = export_to_excel_bytes(evaluations)
        with exp_col1:
            st.download_button(
                label="Download Results as CSV",
                data=csv_bytes,
                file_name="resume_screening_results.csv",
                mime="text/csv",
                width="stretch",
            )
        with exp_col2:
            st.download_button(
                label="Download Results as Excel (.xlsx)",
                data=excel_bytes,
                file_name="resume_screening_results.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                width="stretch",
            )
    except ExportError as exc:
        st.error(f"Could not prepare download files: {exc}")

    with st.expander("Optional: Export Evaluation Results to Google Sheets"):
        st.caption(
            "Only evaluation results are exported to Google Sheets; raw resume files and "
            "resume text are never uploaded."
        )
        with st.expander("Google Sheets Setup Instructions"):
            st.markdown(
                "1. In Google Cloud Console, create a project and enable **Google Sheets API** "
                "and **Google Drive API**.\n"
                "2. Create a **Service Account** and generate a JSON key.\n"
                "3. Either set `GOOGLE_SHEETS_CREDENTIALS_PATH` in your `.env` file, or upload "
                "the JSON key temporarily below (processed in memory only).\n"
                "4. Optionally enter your Google email address below so the newly created "
                "spreadsheet is shared with you automatically."
            )

        sheet_title = st.text_input(
            "Spreadsheet Title (optional)",
            placeholder="AI Resume Screening Results",
            key="gsheet_title",
        )
        share_email = st.text_input(
            "Share Spreadsheet With Email (recommended so you can view it in Google Drive)",
            placeholder="recruiter@company.com",
            key="gsheet_share_email",
        )
        uploaded_creds = st.file_uploader(
            "Optional: Upload Service Account JSON Key (used in memory only)",
            type=["json"],
            accept_multiple_files=False,
            key="gsheet_creds_upload",
        )

        if st.button("Export to Google Sheets", key="gsheet_export_btn"):
            cred_bytes = uploaded_creds.getvalue() if uploaded_creds is not None else None
            with st.spinner("Creating Google Spreadsheet..."):
                try:
                    sheet_url, warning = export_to_google_sheets(
                        evaluations=evaluations,
                        spreadsheet_title=sheet_title,
                        credentials_json_bytes=cred_bytes,
                        share_with_email=share_email,
                    )
                    st.success(f"Exported results to Google Sheets: {sheet_url}")
                    if warning:
                        st.warning(warning)
                except ExportError as exc:
                    st.error(str(exc))


def main() -> None:
    """Main entry point for the Streamlit dashboard."""
    load_project_env()
    _init_session_state()
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        '<div class="main-header">'
        "<h1>AI Resume Screening & Job Matching System</h1>"
        "<p>Objective, weighted AI-assisted resume comparison against your target job description.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    analysis_mode = _render_sidebar()

    col_left, col_right = st.columns([1, 1], gap="large")
    with col_left:
        uploaded_files, _ = _render_upload_section()
    with col_right:
        job_description_input = _render_job_description_section()

    st.divider()
    st.subheader("Section C: Analyse Resumes")
    if analysis_mode == "Demo Mode":
        st.caption(
            "Demo Mode active: resumes are extracted in memory and scored with clearly "
            "labelled simulated evaluations (no OpenAI API key required)."
        )
        if not is_openai_configured():
            st.info(
                f"Running in **Demo Mode** because `OPENAI_API_KEY` is not yet configured in `{ENV_FILE_PATH}`. "
                "Click **Analyse Resumes** to test the full workflow now, or add your key to `.env` "
                "and switch to **Real AI Analysis** in the sidebar."
            )
    else:
        st.caption(
            "Real AI Analysis active: each resume is extracted in memory and evaluated "
            "independently via the OpenAI API."
        )

    analyse_clicked = st.button(
        "Analyse Resumes",
        type="primary",
        width="content",
    )

    if analyse_clicked:
        # Step 1: Validate inputs before starting evaluation.
        try:
            validated_jd = validate_job_description(job_description_input)
            parsed_resumes = parse_uploaded_resumes(uploaded_files)
            if analysis_mode == "Real AI Analysis":
                get_openai_config()
        except (ResumeValidationError, ResumeExtractionError, AIAnalyzerError) as exc:
            st.error(str(exc))
            if analysis_mode == "Real AI Analysis" and isinstance(exc, AIAnalyzerError):
                st.info(
                    f"Setup Tip: Copy `.env.example` to `{ENV_FILE_PATH}` and set "
                    "`OPENAI_API_KEY=sk-...`. Or switch **Analysis Mode** in the sidebar "
                    "to **Demo Mode** to test the workflow without an API key."
                )
            parsed_resumes = []
            validated_jd = ""

        if parsed_resumes and validated_jd:
            progress_bar = st.progress(0, text="Starting resume analysis...")
            status_placeholder = st.empty()

            def _on_progress(current: int, total: int, filename: str) -> None:
                fraction = max(0.0, min(1.0, (current - 1) / total))
                progress_bar.progress(
                    fraction,
                    text=f"Analysing candidate {current} of {total}: {filename}",
                )
                status_placeholder.info(
                    f"Evaluating `{filename}` independently ({current}/{total})..."
                )

            try:
                if analysis_mode == "Demo Mode":
                    with st.spinner("Running Demo Mode simulated evaluation..."):
                        evaluations = evaluate_resumes_demo(
                            resumes=parsed_resumes,
                            job_description=validated_jd,
                            progress_callback=_on_progress,
                        )
                    progress_bar.progress(1.0, text="Demo analysis complete!")
                    status_placeholder.warning(
                        f"Completed simulated Demo Mode evaluation for {len(evaluations)} candidates."
                    )
                else:
                    with st.spinner("Running AI evaluation across all uploaded resumes..."):
                        evaluations = evaluate_resumes(
                            resumes=parsed_resumes,
                            job_description=validated_jd,
                            progress_callback=_on_progress,
                        )
                    progress_bar.progress(1.0, text="Analysis complete!")
                    status_placeholder.success(
                        f"Completed evaluation for {len(evaluations)} candidates."
                    )
                st.session_state["evaluations"] = evaluations
            except AIAnalyzerError as exc:
                progress_bar.empty()
                status_placeholder.empty()
                st.error(str(exc))
            finally:
                # Clear transient in-memory resume texts promptly after processing.
                parsed_resumes.clear()

    if st.session_state["evaluations"]:
        _render_results_dashboard(st.session_state["evaluations"])


if __name__ == "__main__":
    main()
