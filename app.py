from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any, Optional, Tuple

import requests
import streamlit as st


DB_PATH = "patients.db"


EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


@dataclass(frozen=True)
class PatientInput:
    full_name: str
    dob: date
    email: str
    glucose: float
    haemoglobin: float
    cholesterol: float


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS patients (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                dob TEXT NOT NULL,
                email TEXT NOT NULL,
                glucose REAL NOT NULL,
                haemoglobin REAL NOT NULL,
                cholesterol REAL NOT NULL,
                remarks TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_patients_email
            ON patients(email)
            """
        )


def validate_patient_input(
    *,
    full_name: str,
    dob: date,
    email: str,
    glucose: Any,
    haemoglobin: Any,
    cholesterol: Any,
) -> Tuple[Optional[PatientInput], dict[str, str]]:
    errors: dict[str, str] = {}

    full_name = (full_name or "").strip()
    if len(full_name) < 2:
        errors["full_name"] = "Full Name must be at least 2 characters."

    if not isinstance(dob, date):
        errors["dob"] = "Date of Birth is required."
    else:
        if dob > date.today():
            errors["dob"] = "Date of Birth cannot be in the future."

    email = (email or "").strip()
    if not EMAIL_RE.match(email):
        errors["email"] = "Please enter a valid email address."

    def to_float(value: Any, field: str) -> Optional[float]:
        try:
            if value is None or (isinstance(value, str) and value.strip() == ""):
                raise ValueError("empty")
            return float(value)
        except Exception:
            errors[field] = "Must be a numeric value."
            return None

    g = to_float(glucose, "glucose")
    hb = to_float(haemoglobin, "haemoglobin")
    chol = to_float(cholesterol, "cholesterol")

    if g is not None and g < 0:
        errors["glucose"] = "Glucose must be non-negative."
    if hb is not None and hb < 0:
        errors["haemoglobin"] = "Haemoglobin must be non-negative."
    if chol is not None and chol < 0:
        errors["cholesterol"] = "Cholesterol must be non-negative."

    if errors or g is None or hb is None or chol is None:
        return None, errors

    return (
        PatientInput(
            full_name=full_name,
            dob=dob,
            email=email,
            glucose=g,
            haemoglobin=hb,
            cholesterol=chol,
        ),
        {},
    )


def _risk_summary(glucose: float, haemoglobin: float, cholesterol: float) -> Tuple[str, list[str]]:
    """
    Simple, explainable heuristic risk summary (acts as a "custom ML model").
    Units are user-provided; thresholds follow common clinical cutoffs but are not diagnostic.
    """
    tags: list[str] = []

    if glucose >= 126:
        tags.append("High glucose (diabetes risk)")
    elif glucose >= 100:
        tags.append("Borderline glucose (prediabetes risk)")
    else:
        tags.append("Glucose appears within typical range")

    if haemoglobin < 12:
        tags.append("Low haemoglobin (anemia risk)")
    elif haemoglobin > 17.5:
        tags.append("High haemoglobin (possible dehydration/polycythemia)")
    else:
        tags.append("Haemoglobin appears within typical range")

    if cholesterol >= 240:
        tags.append("High cholesterol (cardiovascular risk)")
    elif cholesterol >= 200:
        tags.append("Borderline cholesterol (cardiovascular risk)")
    else:
        tags.append("Cholesterol appears within typical range")

    # Pick the single most relevant keyword to query the external health API.
    if glucose >= 100:
        query = "diabetes"
    elif haemoglobin < 12:
        query = "anemia"
    elif cholesterol >= 200:
        query = "hypercholesterolemia"
    else:
        query = "preventive health"

    return query, tags


def call_external_health_api(condition_query: str) -> Optional[str]:
    """
    External health API integration (no API key required):
    NLM ClinicalTables Conditions API.
    Returns a best-match condition name to enrich the remarks.
    """
    try:
        resp = requests.get(
            "https://clinicaltables.nlm.nih.gov/api/conditions/v3/search",
            params={"terms": condition_query, "maxList": 1},
            timeout=8,
        )
        resp.raise_for_status()
        data = resp.json()
        # Response shape: [count, terms, results, extras]
        # results is a list of rows; first column typically contains the condition name.
        results = data[2] if isinstance(data, list) and len(data) >= 3 else None
        if isinstance(results, list) and len(results) > 0 and isinstance(results[0], list) and len(results[0]) > 0:
            return str(results[0][0])
        return None
    except Exception:
        return None


def generate_remarks(glucose: float, haemoglobin: float, cholesterol: float) -> str:
    condition_query, bullets = _risk_summary(glucose, haemoglobin, cholesterol)
    api_condition = call_external_health_api(condition_query)

    header = "Prediction (based on blood test values):"
    lines = [header] + [f"- {b}" for b in bullets]
    if api_condition:
        lines.append(f"- External health API match: {api_condition}")
    else:
        lines.append("- External health API match: (unavailable)")
    lines.append("Note: This is an informational screening result, not a diagnosis.")
    return "\n".join(lines)


def now_iso() -> str:
    return datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def create_patient(p: PatientInput, remarks: str) -> int:
    ts = now_iso()
    with get_conn() as conn:
        cur = conn.execute(
            """
            INSERT INTO patients (full_name, dob, email, glucose, haemoglobin, cholesterol, remarks, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                p.full_name,
                p.dob.isoformat(),
                p.email,
                p.glucose,
                p.haemoglobin,
                p.cholesterol,
                remarks,
                ts,
                ts,
            ),
        )
        return int(cur.lastrowid)


def update_patient(patient_id: int, p: PatientInput, remarks: str) -> None:
    ts = now_iso()
    with get_conn() as conn:
        conn.execute(
            """
            UPDATE patients
            SET full_name = ?, dob = ?, email = ?, glucose = ?, haemoglobin = ?, cholesterol = ?, remarks = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                p.full_name,
                p.dob.isoformat(),
                p.email,
                p.glucose,
                p.haemoglobin,
                p.cholesterol,
                remarks,
                ts,
                patient_id,
            ),
        )


def delete_patient(patient_id: int) -> None:
    with get_conn() as conn:
        conn.execute("DELETE FROM patients WHERE id = ?", (patient_id,))


def list_patients() -> list[sqlite3.Row]:
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM patients ORDER BY updated_at DESC, id DESC").fetchall()
        return list(rows)


def get_patient(patient_id: int) -> Optional[sqlite3.Row]:
    with get_conn() as conn:
        row = conn.execute("SELECT * FROM patients WHERE id = ?", (patient_id,)).fetchone()
        return row


def main() -> None:
    st.set_page_config(page_title="Health Prediction", page_icon="🩺", layout="wide")
    init_db()

    st.title("Health Prediction Application")
    st.caption("CRUD patient records + prediction remarks from blood test values (with external health API enrichment).")

    rows = list_patients()

    with st.sidebar:
        st.subheader("Actions")
        mode = st.radio("Choose mode", ["Create", "View / Edit", "Delete"], index=0)
        selected_id: Optional[int] = None
        if rows:
            selected_id = st.selectbox(
                "Select patient record",
                options=[int(r["id"]) for r in rows],
                format_func=lambda rid: f"#{rid} - {get_patient(rid)['full_name'] if get_patient(rid) else 'Unknown'}",
            )
        else:
            st.info("No records yet. Create your first patient.")

    if mode == "Create":
        st.subheader("Create patient record")
        with st.form("create_form", clear_on_submit=True):
            c1, c2, c3 = st.columns(3)
            with c1:
                full_name = st.text_input("Full Name*", placeholder="e.g., Aditi Sharma")
                dob = st.date_input("Date of Birth*", value=None)
            with c2:
                email = st.text_input("Email Address*", placeholder="e.g., aditi@example.com")
                glucose = st.text_input("Glucose*", placeholder="e.g., 98")
            with c3:
                haemoglobin = st.text_input("Haemoglobin*", placeholder="e.g., 13.5")
                cholesterol = st.text_input("Cholesterol*", placeholder="e.g., 185")

            submitted = st.form_submit_button("Create & Predict Remarks")
            if submitted:
                p, errors = validate_patient_input(
                    full_name=full_name,
                    dob=dob,
                    email=email,
                    glucose=glucose,
                    haemoglobin=haemoglobin,
                    cholesterol=cholesterol,
                )
                if errors:
                    for k, msg in errors.items():
                        st.error(f"{k.replace('_', ' ').title()}: {msg}")
                else:
                    assert p is not None
                    with st.spinner("Generating remarks (calling external health API)..."):
                        remarks = generate_remarks(p.glucose, p.haemoglobin, p.cholesterol)
                    new_id = create_patient(p, remarks)
                    st.success(f"Created patient record #{new_id}.")
                    st.text_area("Generated Remarks", remarks, height=160)

    elif mode == "View / Edit":
        st.subheader("View / Edit patient record")
        if not selected_id:
            st.warning("No record selected.")
            return

        row = get_patient(int(selected_id))
        if not row:
            st.error("Selected record not found.")
            return

        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**Current record**")
            st.json({k: row[k] for k in row.keys() if k not in {"remarks"}})
        with c2:
            st.markdown("**Current remarks**")
            st.text_area("Remarks", row["remarks"], height=220, disabled=True)

        st.markdown("---")
        st.markdown("**Edit fields (updates remarks automatically)**")

        with st.form("edit_form"):
            e1, e2, e3 = st.columns(3)
            with e1:
                full_name = st.text_input("Full Name*", value=row["full_name"])
                dob = st.date_input("Date of Birth*", value=date.fromisoformat(row["dob"]))
            with e2:
                email = st.text_input("Email Address*", value=row["email"])
                glucose = st.text_input("Glucose*", value=str(row["glucose"]))
            with e3:
                haemoglobin = st.text_input("Haemoglobin*", value=str(row["haemoglobin"]))
                cholesterol = st.text_input("Cholesterol*", value=str(row["cholesterol"]))

            save = st.form_submit_button("Save Changes & Re-Predict Remarks")
            if save:
                p, errors = validate_patient_input(
                    full_name=full_name,
                    dob=dob,
                    email=email,
                    glucose=glucose,
                    haemoglobin=haemoglobin,
                    cholesterol=cholesterol,
                )
                if errors:
                    for k, msg in errors.items():
                        st.error(f"{k.replace('_', ' ').title()}: {msg}")
                else:
                    assert p is not None
                    with st.spinner("Updating remarks (calling external health API)..."):
                        remarks = generate_remarks(p.glucose, p.haemoglobin, p.cholesterol)
                    update_patient(int(selected_id), p, remarks)
                    st.success("Record updated.")
                    st.text_area("New Remarks", remarks, height=160)
                    st.rerun()

        st.markdown("---")
        st.subheader("All records")
        st.dataframe(
            [
                {
                    "ID": r["id"],
                    "Full Name": r["full_name"],
                    "DOB": r["dob"],
                    "Email": r["email"],
                    "Glucose": r["glucose"],
                    "Haemoglobin": r["haemoglobin"],
                    "Cholesterol": r["cholesterol"],
                    "Updated": r["updated_at"],
                }
                for r in rows
            ],
            use_container_width=True,
            hide_index=True,
        )

    else:  # Delete
        st.subheader("Delete patient record")
        if not selected_id:
            st.warning("No record selected.")
            return

        row = get_patient(int(selected_id))
        if not row:
            st.error("Selected record not found.")
            return

        st.warning("This action cannot be undone.")
        st.write(f"Selected: **#{row['id']} - {row['full_name']}** ({row['email']})")
        confirm = st.checkbox("I understand and want to delete this record.")
        if st.button("Delete", type="primary", disabled=not confirm):
            delete_patient(int(selected_id))
            st.success("Record deleted.")
            st.rerun()


if __name__ == "__main__":
    main()
