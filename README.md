# Data Audit – Dataset Quality & Leakage Analysis Tool

**A web-based tool to evaluate dataset quality, identify potential data leakage risks, and assess Machine Learning task and model suitability — without writing code. Audit results can be downloaded as a formatted PDF report.**

<p align="center">
  <a href="https://data-audit-peach.vercel.app/"><strong>Live Demo</strong></a> ·
  <a href="https://github.com/shalininadar66/Data-Audit"><strong>GitHub Repository</strong></a>
</p>

---

## Table of Contents

- [Overview](#overview)
- [Live Application](#live-application)
- [Key Features](#key-features)
- [How It Works](#how-it-works)
- [API Endpoints](#api-endpoints)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Installation and Local Setup](#installation-and-local-setup)
- [Deployment](#deployment)
- [Scoring Methodology](#scoring-methodology)
- [Testing and Validation](#testing-and-validation)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)
- [Project Structure](#project-structure)
- [Who Can Use Data Audit?](#who-can-use-data-audit)
- [Contributing](#contributing)
- [Author](#author)
- [License](#license)

---

## Overview

Data Audit is a web application designed to help users understand the quality, structure, and Machine Learning readiness of CSV datasets. Users can upload a dataset through a simple interface and receive an automated audit report containing dataset statistics, data quality indicators, potential leakage signals, and recommendations for suitable Machine Learning tasks and models. The complete report can be downloaded as a professionally formatted PDF document for sharing, documentation, or record-keeping.

The tool aims to make preliminary dataset auditing more accessible to students, data analysts, data scientists, and Machine Learning practitioners without requiring them to write code or manually inspect every column.

Its leakage screening is validated against datasets with deliberately planted leaks (see [Testing and Validation](#testing-and-validation)), so a clean result is backed by checks that are known to catch common leakage patterns.

## Live Application

**Try Data Audit:** https://data-audit-peach.vercel.app/

The application is deployed using:
- **Frontend:** Vercel
- **Backend:** Render

> Note: The backend uses Render's free instance, which may spin down after inactivity. The first request after a period of inactivity can take longer to complete.

## Key Features

### 1. Dataset Quality Analysis
- Calculates an overall dataset quality score out of 100.
- Identifies missing values and missing-value percentages.
- Detects duplicate rows.
- Identifies constant columns, empty rows, and ID-like columns.
- Flags high-cardinality categorical columns.
- Examines numeric outliers using the Interquartile Range (IQR) method.
- Checks numeric-like fields for invalid values.
- Identifies inconsistent leading or trailing whitespace in text fields.
- Applies configured range checks to recognized columns, such as age, marks, and percentages.

### 2. Column-Level Statistics
Provides information about individual dataset columns, including:
- Column names and data types.
- Missing-value counts and percentages.
- Unique-value counts.
- Outlier statistics for applicable numeric columns.
- Other structural and data quality indicators.

### 3. Potential Data Leakage Screening
- Detects ID-like columns that may require review before model training.
- Identifies duplicate rows.
- When a target column is supplied, checks for potential direct target copies.
- Flags very strong numeric associations with the target.
- Identifies suspicious target-related column names.
- Flags identifier columns (including camelCase names such as `customerID`) whose values repeat across rows, because a random train/test split could place the same entity in both sets.
- Detects single-feature predictive power: a categorical or numeric column that alone almost perfectly determines the target can be a post-outcome column with an innocent name, which correlation screening cannot judge.

The leakage score is a rule-based risk index based on detected signals. It is **not a probability that leakage exists**. A high correlation or suspicious column is a reason to investigate, not proof of leakage.

### 4. Machine Learning Task Suitability
Assesses how well the observed dataset structure aligns with supported Machine Learning tasks, including:
- Classification
- Regression
- Clustering
- Time-series forecasting
- Anomaly detection
- Dimensionality reduction
- Recommendation systems
- Ranking

The assessment considers relevant dataset characteristics, available target information, feature types, dataset size, and other task-specific indicators. Numeric-coded class labels (for example, a `0/1` churn column) are recognised as valid classification targets.

### 5. Machine Learning Model Recommendations
- Suggests candidate models based on dataset characteristics and task suitability.
- Evaluates model-data alignment using implemented rule-based checks.
- Highlights potential compatibility concerns.
- Provides recommendations related to preprocessing, feature types, target compatibility, and dataset readiness.
- Can compare the selected task with alternative Machine Learning tasks when enabled.
- Accepts models that are commonly used for more than one task (for example, DBSCAN for both clustering and anomaly detection) without reporting a false mismatch.

### 6. Simple Web Interface
- Upload and analyse CSV datasets through a browser.
- Select optional analysis inputs, such as a target column and intended Machine Learning task.
- View audit results through a structured dashboard.
- Review scores, statistics, findings, and recommendations without manually writing analysis code.
- Download the complete report as a PDF with a single click from the results page.

### 7. Downloadable PDF Report
Export the entire audit as a structured, print-ready PDF document:
- **Cover page** showing the dataset name, size, overall status, quality score, and generation date.
- **Table of contents** with page numbers, plus clickable bookmarks in the PDF viewer's sidebar.
- **Numbered sections and sub-sections** (for example, 3. Data Quality → 3.2 Score breakdown) for easy navigation.
- **Formatted tables** with repeating header rows across pages and alternating row shading for readability.
- **Complete coverage** of every part of the audit: executive summary, dataset overview, data quality, missing values, column-level statistics, target analysis, leakage screening, ML task suitability, model suitability, intended-use context, suggested task and model combinations, and the final assessment with recommendations.
- **Page headers and footers** with page numbers and a note that the results come from rule-based screening.
- Sections for optional inputs (target, task, model, context) appear with an explanatory note when that information was not supplied.
- Very long free-text fields (such as a long dataset description) are shortened in the PDF so the report always generates.

### 8. Robust CSV Handling
- Reads UTF-8 files (with or without the byte-order mark that Excel adds) and falls back to a second encoding for files saved with accented characters.
- Detects semicolon, tab, and pipe delimiters when a file would otherwise be read as a single column.
- Matches the target column name ignoring letter case and surrounding spaces (typing `churn` finds a column named `Churn`).
- Handles infinite values and entirely empty columns without failing the audit.

## How It Works

1. **Upload:** The user uploads a CSV dataset through the web interface.
2. **Read:** The backend reads the CSV into a Pandas DataFrame, handling common encodings and delimiters.
3. **Inspect:** The application analyses the dataset's structure, data types, missing values, duplicates, and other quality indicators.
4. **Assess leakage:** The application checks for rule-based leakage risk signals. Target-dependent checks are performed when a valid target column is provided.
5. **Evaluate suitability:** If task or model information is supplied, the application evaluates the dataset against the implemented suitability criteria.
6. **Generate results:** The application returns the calculated scores, findings, statistics, and recommendations to the frontend.
7. **Display:** The frontend presents the audit results in a readable dashboard.
8. **Export (optional):** The user can click **Download PDF report**. The frontend sends the audit results to the backend, which renders them into a formatted PDF using ReportLab and returns the file for download.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Service status. |
| GET | `/health` | Health check. |
| POST | `/api/audit` | Upload a CSV (plus optional `target`, `task`, `model`, `intended_use`, `description`) and receive the audit report as JSON. |
| POST | `/api/report/pdf` | Send the JSON report returned by `/api/audit` and receive it as a PDF download. This is the endpoint used by the **Download PDF report** button, so the CSV does not need to be uploaded again. |
| POST | `/api/audit/pdf` | Upload a CSV with the same fields as `/api/audit` and receive the full report directly as a PDF. |

Interactive API documentation is available at `/docs` when the backend is running.

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, TypeScript, Vite |
| Backend | Python, FastAPI |
| Data Processing | Pandas, NumPy |
| PDF Report Generation | ReportLab |
| API Communication | HTTP, JSON, multipart file uploads |
| Frontend Deployment | Vercel |
| Backend Deployment | Render |
| Version Control | Git, GitHub |

## System Architecture

```text
                 USER
                   |
                   v
          React + TypeScript UI
             (Vercel Hosting)
                   |
                   | HTTP API Request
                   | CSV File Upload
                   v
             FastAPI Backend
             (Render Hosting)
                   |
                   v
         Pandas Data Processing
                   |
          +--------+---------+
          |        |         |
          v        v         v
        Data    Leakage    Task & Model
       Quality   Checks    Suitability
          |        |         |
          +--------+---------+
                   |
                   v
           Audit Report JSON
                   |
          +--------+---------+
          |                  |
          v                  v
   Frontend Dashboard   ReportLab PDF Generator
                             |
                             v
                   Downloadable PDF Report
```

## Installation and Local Setup

Follow these instructions if you want to run the project on your computer.

### Prerequisites

Install the following:
- Python 3.10 or a compatible version supported by your dependencies.
- Node.js and npm.
- Git.

### 1. Clone the Repository

```bash
git clone https://github.com/shalininadar66/Data-Audit.git
cd Data-Audit
```

### 2. Set Up the Backend

Open a terminal in the project directory:

```bash
cd backend
```

Create and activate a virtual environment.

**Windows:**

```bash
python -m venv venv
venv\Scripts\activate
```

Install the Python dependencies:

```bash
pip install -r requirements.txt
```

> **Required packages:** `fastapi`, `uvicorn`, `pandas`, `numpy`, `python-multipart` and `reportlab`. The PDF export needs `reportlab`; make sure it is listed in `requirements.txt` so that it is installed both locally and on Render.
>
> **Tip:** Pin the versions you have tested (for example, `pandas==<version>`). Package versions differ between environments (for instance, pandas 2 and pandas 3 treat text columns differently), and unpinned requirements can make a deployed build behave differently from your local one. Run `pip freeze` and copy the lines for these packages into `requirements.txt`.

Start the FastAPI server:

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

The backend should now be available at:

- API root: http://127.0.0.1:8000/
- Interactive API documentation: http://127.0.0.1:8000/docs

Keep this terminal running while using the locally hosted frontend.

### 3. Set Up the Frontend

Open a **second terminal** in the project directory.

```bash
cd frontend
npm install
```

Create a `.env` file inside the `frontend` directory with the following variable:

```env
VITE_API_URL=http://127.0.0.1:8000
```

Start the frontend:

```bash
npm run dev
```

Open the local URL displayed in the terminal, usually:

http://localhost:5173/

### 4. Stop the Application

To stop either development server, select its terminal and press:

```text
Ctrl + C
```

## Deployment

The deployed application uses two services:

**Frontend — Vercel**

https://data-audit-peach.vercel.app/

**Backend — Render**

https://data-audit-co27.onrender.com/

The frontend communicates with the backend through the configured `VITE_API_URL` environment variable. For a production deployment, this variable must point to the deployed backend URL (without a trailing slash), and the backend must allow requests from the deployed frontend origin.

**Updating a deployment**
1. Push your changes to GitHub. Vercel and Render redeploy automatically when auto-deploy is enabled; otherwise trigger a manual deploy.
2. Make sure `reportlab` is included in the backend's `requirements.txt` so Render installs it during the build. The PDF download will not work without it.
3. If you change `VITE_API_URL` in Vercel, redeploy the frontend, because Vite reads environment variables at build time.
4. Check the Render logs if the backend fails to start, and open `/docs` on the backend URL to confirm that the endpoints are available.

## Scoring Methodology

### Dataset Quality Score

The quality score uses a deterministic, weighted, rule-based approach with a maximum of 100 points.

| Parameter | Weight |
|---|---:|
| Completeness | 22 |
| Duplicate integrity | 18 |
| Outlier burden | 8 |
| Constant columns | 4 |
| High-cardinality columns | 4 |
| ID-like columns | 4 |
| Empty rows | 4 |
| Data type validity | 15 |
| Text consistency | 11 |
| Range validity | 10 |
| **Total** | **100** |

Each category receives a deduction based on the measured data issues, bounded by its assigned weight.

The implemented score bands are:
- **90–100:** Excellent
- **75–89:** Good, with issues to review
- **50–74:** Needs cleaning
- **0–49:** Poor

These scores describe the issues detected by the implemented checks. They do not certify that a dataset is error-free.

### Leakage Risk Score

The leakage score is a rule-based index ranging from 0 to 100:
- Lower scores indicate fewer detected leakage signals.
- Higher scores indicate more or stronger detected signals.

| Component | Contribution |
|---|---|
| ID-like columns (including camelCase names such as `customerID`) | 2.5 points each, up to 15 |
| Duplicate rows | Scaled by the duplicate percentage, up to 15 |
| Repeated identifiers across rows | 7.5 points per identifier column, up to 15 |
| Target-dependent signals (direct copy, very strong association, near-perfect single-feature predictor) | 70 points once if any high-severity signal is found |
| Target-dependent signals (suspicious target-related names only) | 25 points per distinct column, up to 70 |

The total is capped at 100. Target-dependent checks run only when a valid target column is supplied. Several rules that point to the same column are counted once for that column.

A score of zero does not guarantee that a dataset is leakage-free. The tool does not replace a proper train-test split, time-aware validation where appropriate, or a review of the data-generation process.

### Task and Model Suitability

Task and model suitability scores are calculated using implemented structural and compatibility rules. They indicate how well the available dataset characteristics match the checks defined by the application.

They are **not trained-model accuracy scores** and do not guarantee that a recommended model will perform well on unseen data.

## Testing and Validation

The `leakage_tests/` folder contains two small datasets and the script that generates them. They are used to confirm that the leakage screening catches planted leaks and does not raise false alarms on clean data.

| File | Description |
|---|---|
| `clean_control.csv` | A realistic dataset with noisy relationships only. |
| `planted_leakage.csv` | The same kind of data with three deliberately planted leaks. |
| `make_leakage_test_data.py` | Regenerates both files (`python make_leakage_test_data.py`; requires NumPy and Pandas). |

The planted leaks are:
1. A post-outcome categorical column (`account_status`) that almost perfectly mirrors the target.
2. A post-outcome numeric column (`days_since_last_login`) that only exists for churned customers.
3. The same `customerID` repeated across many rows, which a random split would place on both sides.

**How to run the test:** upload a file to the live app (or to a local instance), enter `churn` as the target column and choose **Classification** as the task.

| Dataset | Expected result |
|---|---|
| `clean_control.csv` | Leakage score close to zero; only `customerID` noted as an identifier. |
| `planted_leakage.csv` | High leakage score with findings for `account_status`, `days_since_last_login` and the repeated `customerID`. |

A clean score on a real dataset is more meaningful once the tool is known to detect planted cases like these.

## Limitations

- The application currently accepts CSV datasets.
- Quality checks are rule-based and may not detect every data issue.
- Outliers may be legitimate observations and require contextual review.
- Leakage screening is based on detectable signals and cannot identify every form of leakage. The tool analyses a single CSV, so it cannot check whether the same entity appears on both sides of an existing train/test split; it can only warn when identifiers repeat within the file.
- Single-feature predictor checks only flag near-perfect relationships (about 99% accuracy for classification targets); weaker post-outcome columns can still be missed.
- Task and model suitability depend on the implemented rules and the information supplied by the user.
- Range checks apply only to recognized column names with configured rules. Because the rules are applied by name, a column named exactly `score` is checked against a 0–100 range, which may not suit every dataset (for example, credit scores).
- Model recommendations are preliminary suggestions; actual performance requires preprocessing, model training, suitable validation, and evaluation.
- Large CSV files may require more processing time or exceed the hosting service's resource limits. There is currently no upload size limit.
- The deployed backend may take longer to respond after inactivity because of free-tier hosting behavior.
- The PDF report uses a standard Latin font, so column names or values containing non-Latin characters may not display correctly in the PDF. Very wide datasets produce longer PDFs.
- The PDF contains the same information as the on-screen report; it does not add new analysis.

## Future Enhancements

Potential future improvements include:
- Support for additional data formats, such as Excel and Parquet.
- More configurable domain-specific validation rules.
- Advanced leakage checks based on train-test overlap (for example, uploading separate train and test files) and temporal validation.
- Downloadable audit reports in CSV format (PDF reports are already available).
- Charts and visualisations, such as missing-value and score charts, inside the PDF report.
- Additional explainability for scores and recommendations.
- More comprehensive model evaluation workflows.
- Enhanced handling of large datasets, including upload size limits and background processing.
- Automated tests (for example, `pytest`) that run the leakage test datasets on every change.
- Automated data-cleaning suggestions and optional preprocessing.

These are possible extensions and are not necessarily implemented in the current version.

## Project Structure

The main application is organized into separate frontend and backend components.

```text
Data-Audit/
├── backend/
│   ├── app/
│   │   ├── main.py            # API routes, audit engine and PDF report generation
│   │   ├── quality_engine.py
│   │   ├── leakage_engine.py
│   │   └── ...
│   └── requirements.txt       # includes reportlab for PDF export
├── frontend/
│   ├── src/
│   │   ├── App.tsx            # dashboard and "Download PDF report" button
│   │   ├── App.css
│   │   └── ...
│   ├── package.json
│   └── ...
├── leakage_tests/             # planted-leakage and clean-control datasets used to validate leakage checks
│   ├── clean_control.csv
│   ├── planted_leakage.csv
│   └── make_leakage_test_data.py
└── README.md
```

*Note: The structure above illustrates the main components. Individual files may differ depending on the current repository version.*

## Who Can Use Data Audit?

- Students learning data analysis and Machine Learning.
- Data analysts performing initial dataset inspections.
- Data scientists preparing datasets for modelling.
- Machine Learning practitioners reviewing preliminary data quality and leakage risks.
- Researchers seeking a quick, code-free overview of CSV datasets, with a shareable PDF report.

## Contributing

Suggestions, bug reports, and improvements are welcome.

1. Fork the repository.
2. Create a feature branch.
3. Make and test your changes.
4. Submit a pull request describing the changes.

## Author

**Shalini Nadar**

BSc Data Science Student

GitHub: https://github.com/shalininadar66

## License

No license has been specified here. If you intend to let others reuse, modify, or distribute this project, consider adding an appropriate open-source license file to the repository.

---

**Data Audit — Understand your data before you build your models.**
