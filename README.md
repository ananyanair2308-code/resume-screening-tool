# AI Resume Screening & Job Matching System

A modern, privacy-conscious HR screening web application built with **Python**, **Streamlit**, and the **OpenAI API**. Upload 3 to 5 candidate resumes (PDF or TXT), provide a target job description, and generate transparent, evidence-based match scores, skill gap analyses, and exportable reports (CSV, formatted Excel, and optional Google Sheets).

---

## Features

- **Multi-Resume Upload & Validation**: Accepts 3–5 resumes in `.pdf` or `.txt` format with clear validation messages for invalid file counts, unsupported formats, encrypted PDFs, or empty files.
- **Flexible Job Description Input**: Paste a job description directly or upload a `.txt` file.
- **Weighted, Independent AI Evaluation**: Every candidate is evaluated independently against the exact same criteria:
  - Required Skills Match (**35%**)
  - Relevant Experience (**25%**)
  - Educational Qualifications (**15%**)
  - Job Role Relevance (**15%**)
  - Additional Relevant Skills (**10%**)
- **Fairness & Evidence Guardrails**: Scores are strictly grounded in resume evidence; missing details are marked as `"Not specified"`; protected characteristics are excluded; career gaps are not automatically penalised; and scores serve strictly as decision-support.
- **Interactive HR Dashboard**:
  - Summary metric cards (Highest-Scoring Candidate, Average Match Score, Total Analysed)
  - Ranked comparison table with color-coded match score indicators
  - Detailed candidate view with criteria breakdown, matching/missing skills, experience summary, and exactly 3 evidence-based reasons
- **Report Exports**:
  - Formatted **Excel (.xlsx)** workbook (`Screening Results` + `Summary` sheets)
  - **CSV (.csv)** download
  - Optional **Google Sheets** export using Service Account credentials (exports evaluation results only, never raw resumes)

---

## Project Structure

```text
resume-screening-tool/
├── app.py                     # Streamlit frontend and dashboard
├── resume_parser.py           # PDF/TXT validation and in-memory text extraction
├── ai_analyzer.py             # OpenAI API integration, rubric prompt, and validation
├── results_export.py          # CSV, Excel (OpenPyXL), and optional Google Sheets export
├── requirements.txt           # Python dependencies
├── .env.example               # Template environment configuration
├── .gitignore                 # Excludes .env, credentials, and cache files
├── README.md                  # Documentation and setup guide
├── sample_data/               # Sample job descriptions and resumes for testing
│   ├── sample_job_description.txt
│   ├── sample_job_description_data_analyst.txt
│   ├── sample_resume.txt
│   ├── sample_resume_2.txt
│   ├── sample_resume_3.txt
│   ├── sample_resume_4.txt
│   └── sample_resume_5_missing_info.txt
└── tests/                     # Automated pytest test suite
    └── test_screening_tool.py
```

---

## Installation & Setup

### 1. Prerequisites

- **Python 3.10 or higher** ([python.org/downloads](https://www.python.org/downloads/))
- An **OpenAI API key** for **Real AI Analysis** (optional if you only want to preview **Demo Mode**)

### 2. Create a Virtual Environment & Install Dependencies

Open a terminal inside the `resume-screening-tool` folder:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-local.txt
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-local.txt
```

### 3. Obtain and Configure Your OpenAI API Key

1. Sign in or create an account at [platform.openai.com](https://platform.openai.com/).
2. Navigate to **API Keys** (Dashboard → API keys) and click **Create new secret key**.
3. Copy the generated key (it starts with `sk-...`). Ensure your OpenAI account has active API billing/credits.
4. Create a `.env` file in the project root by copying `.env.example`:

   **Windows (PowerShell):**
   ```powershell
   Copy-Item .env.example .env
   ```

   **macOS / Linux:**
   ```bash
   cp .env.example .env
   ```

5. Open `.env` in the `resume-screening-tool/` project root (next to `app.py` and `ai_analyzer.py`) and replace `your_openai_api_key_here` with your real key (no quotes or extra spaces):
   ```env
   OPENAI_API_KEY=sk-your-actual-key-here
   OPENAI_MODEL=gpt-4o-mini
   ```

6. Verify in the app sidebar under **System Status** that it displays **OpenAI API Key: Configured**. The application loads `.env` directly from the project root directory using `python-dotenv`.

> **Security Note:** Never commit `.env` to Git or paste your API key into source code, UI inputs, or screenshots.

---

## Analysis Modes (Real AI vs Demo Mode)

Use the **Analysis Mode** selector in the sidebar to switch between two explicit modes:

- **Real AI Analysis:** Calls the OpenAI API using `OPENAI_API_KEY` from `.env`, evaluates each resume independently, and generates genuine candidate-specific scores and three evidence-based reasons. If the API key is missing or invalid, the app shows a clear configuration error and **never** silently switches to Demo Mode.
- **Demo Mode:** Works without an OpenAI API key. Produces clearly labelled simulated results (`[Simulated Demo Result]`) with candidate-specific scores and three reasons so you can test the full upload, comparison table, candidate breakdown, and CSV/Excel export workflow offline.

---

## Running the Application Locally

From the `resume-screening-tool` directory (with your virtual environment activated):

```bash
streamlit run app.py
```

Streamlit will open the dashboard automatically in your browser (typically at `http://localhost:8501`).

### Quick Test Walkthrough

1. In **Section A: Upload Resumes**, select 3 to 5 files from `sample_data/` (for example: `sample_resume.txt`, `sample_resume_2.txt`, `sample_resume_3.txt`, `sample_resume_4.txt`, and `sample_resume_5_missing_info.txt`).
2. In **Section B: Job Description**, upload `sample_data/sample_job_description.txt` (or paste your own job description).
3. In **Section C: Analyse Resumes**, click **Analyse Resumes**.
4. Inspect the ranked comparison table, detailed candidate breakdown, and download CSV/Excel reports.

---

## Deploying to Vercel

This repository includes a Vercel-ready serverless backend (`api/index.py`), static dashboard (`public/index.html`), and `vercel.json`, with a lightweight root `requirements.txt` so it fits comfortably within Vercel's Python serverless bundle limit.

1. Import the GitHub repository in [vercel.com/new](https://vercel.com/new).
2. *(Optional for Real AI Analysis)* Add `OPENAI_API_KEY` (and `OPENAI_MODEL=gpt-4o-mini`) under **Project Settings → Environment Variables**. Without an API key, **Demo Mode** works out of the box.
3. Click **Deploy**.

---

## Optional: Google Sheets Export Setup

The core application works completely without Google Sheets. If you want to enable one-click export to Google Sheets:

1. Go to the [Google Cloud Console](https://console.cloud.google.com/) and create or select a project.
2. Enable both the **Google Sheets API** and the **Google Drive API** under **APIs & Services → Library**.
3. Go to **APIs & Services → Credentials → Create Credentials → Service Account**.
4. Open the created Service Account, go to the **Keys** tab, click **Add Key → Create new key → JSON**, and download the JSON file.
5. Configure credentials in either of two ways:
   - **Via `.env`**: Store the key safely outside version control and set `GOOGLE_SHEETS_CREDENTIALS_PATH=C:/path/to/service_account.json` in `.env`.
   - **Via the Dashboard UI**: Upload the JSON key inside the optional *Export Evaluation Results to Google Sheets* panel (used in memory only).
6. Enter your Google email address in **Share Spreadsheet With Email** so you receive access to the created spreadsheet.

---

## Security & Privacy Practices

- Candidate resumes contain confidential personal information.
- Uploaded files are read in memory only and are never saved permanently on disk.
- Evaluation results exported to CSV, Excel, or Google Sheets contain structured assessment summaries only — never raw resume text or files.
- API keys are loaded from `.env` via `python-dotenv` and are never displayed in the UI or logs.

---

## Running Automated Tests

Run the test suite with:

```bash
pytest -v
```
