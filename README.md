# Health Prediction Application (CRUD + AI/ML API)

This is a simple, clean **Health Prediction** app that stores patient blood test data and generates a **Remarks** prediction using:

- **CRUD** operations (Create / Read / Update / Delete)
- **Validation** (email format, DOB not in the future, numeric blood values)
- **Persistent storage** via **SQLite** (`patients.db`)
- **External health API integration** (NLM ClinicalTables Conditions API) to enrich the prediction

## Tech Stack

- Python
- Streamlit (UI)
- SQLite (persistent DB)
- Requests (API call)

## How to Run

### 1) Create a virtual environment (recommended)

```bash
python -m venv .venv
```

### 2) Activate it

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

### 3) Install dependencies

```bash
pip install -r requirements.txt
```

### 4) Start the app

```bash
streamlit run app.py
```

The app will open in your browser. Your data is stored locally in `patients.db`.

## Notes on “AI/ML API Integration”

The app generates a prediction using an explainable heuristic model (screening-style rules from common cutoffs) and then **calls an external health API** to fetch the best matching condition name:

- API: NLM ClinicalTables — Conditions Search
- Used to enrich the “Remarks” field with a best-match condition label.

## Fields

- Full Name
- Date of Birth
- Email Address
- Glucose
- Haemoglobin
- Cholesterol
- Remarks (auto-generated)

