import os
import json
import sqlite3
import hashlib
import secrets
from datetime import datetime
from functools import wraps

import numpy as np
import pandas as pd
import joblib
from flask import (Flask, render_template, request, redirect, url_for,
                   session, jsonify, flash, send_file)

app = Flask(__name__)
app.secret_key = secrets.token_hex(32)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DB_PATH     = os.path.join(BASE_DIR, "edupredict.db")
MODEL_PATH  = os.path.join(BASE_DIR, "models", "best_model.pkl")
META_PATH   = os.path.join(BASE_DIR, "models", "model_metadata.json")
DATA_PATH   = os.path.join(BASE_DIR, "data", "student_performance.csv")
UPLOAD_DIR  = os.path.join(BASE_DIR, "data", "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

FEATURES = ["Study_Hours", "Attendance", "Previous_Score", "Sleep_Hours"]

# ── Score thresholds (admin-configurable via DB) ────────────────────────────
DEFAULT_THRESHOLDS = {"excellent": 85, "good": 70, "average": 50}

# ── Database ──────────────────────────────────────────────────────────────────
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_db()
    cur = conn.cursor()
    cur.executescript("""
    CREATE TABLE IF NOT EXISTS students (
        id          INTEGER PRIMARY KEY AUTOINCREMENT,
        name        TEXT NOT NULL,
        student_id  TEXT UNIQUE NOT NULL,
        email       TEXT UNIQUE NOT NULL,
        password    TEXT NOT NULL,
        department  TEXT,
        semester    TEXT,
        academic_year TEXT,
        created_at  TEXT DEFAULT (datetime('now'))
    );
    CREATE TABLE IF NOT EXISTS predictions (
        id              INTEGER PRIMARY KEY AUTOINCREMENT,
        student_db_id   INTEGER NOT NULL,
        exam_name       TEXT,
        study_hours     REAL NOT NULL,
        attendance      REAL NOT NULL,
        previous_score  REAL NOT NULL,
        sleep_hours     REAL NOT NULL,
        predicted_score REAL NOT NULL,
        performance     TEXT NOT NULL,
        created_at      TEXT DEFAULT (datetime('now')),
        FOREIGN KEY (student_db_id) REFERENCES students(id)
    );
    CREATE TABLE IF NOT EXISTS settings (
        key   TEXT PRIMARY KEY,
        value TEXT NOT NULL
    );
    INSERT OR IGNORE INTO settings VALUES ('excellent_threshold', '85');
    INSERT OR IGNORE INTO settings VALUES ('good_threshold', '70');
    INSERT OR IGNORE INTO settings VALUES ('average_threshold', '50');
    """)
    conn.commit()
    conn.close()

init_db()

# ── Helpers ───────────────────────────────────────────────────────────────────
def hash_password(pw: str) -> str:
    return hashlib.sha256(pw.encode()).hexdigest()

def get_thresholds():
    conn = get_db()
    rows = conn.execute("SELECT key, value FROM settings").fetchall()
    conn.close()
    t = {r["key"]: int(r["value"]) for r in rows}
    return (
        t.get("excellent_threshold", 85),
        t.get("good_threshold", 70),
        t.get("average_threshold", 50),
    )

def classify(score: float) -> tuple:
    exc, good, avg = get_thresholds()
    if score >= exc:
        return "Excellent", "success"
    elif score >= good:
        return "Good", "primary"
    elif score >= avg:
        return "Average", "warning"
    else:
        return "Needs Improvement", "danger"

def load_model():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

def predict_score(study_hours, attendance, previous_score, sleep_hours):
    model = load_model()
    if model is None:
        raise FileNotFoundError("Model file not found. Please train the model first.")
    X = pd.DataFrame([[study_hours, attendance, previous_score, sleep_hours]],
                     columns=FEATURES)
    score = float(model.predict(X)[0])
    return round(float(np.clip(score, 0, 100)), 2)

def build_recommendations(study_hours, attendance, previous_score, sleep_hours, predicted):
    recs = []
    weak_areas = []

    if study_hours < 6:
        weak_areas.append("Study Hours")
        recs.append({
            "area": "Study Hours",
            "icon": "book",
            "suggestions": [
                "Create a daily study timetable with at least 6 hours of focused study.",
                "Break study sessions into 45-minute blocks with 10-minute breaks (Pomodoro technique).",
                "Prioritize subjects you find most challenging during peak concentration hours.",
                "Track your daily study hours to maintain consistency.",
            ]
        })

    if attendance < 75:
        weak_areas.append("Attendance")
        recs.append({
            "area": "Attendance",
            "icon": "calendar-check",
            "suggestions": [
                "Aim to attend at least 75% of all classes consistently.",
                "Inform your teachers in advance if you must miss class.",
                "Review notes from missed classes the same day.",
                "Regular attendance helps you follow the curriculum without gaps.",
            ]
        })

    if previous_score < 60:
        weak_areas.append("Previous Score")
        recs.append({
            "area": "Previous Score",
            "icon": "clipboard-check",
            "suggestions": [
                "Solve at least 10 previous exam papers to understand question patterns.",
                "Identify topics you answered incorrectly and revise them thoroughly.",
                "Take weekly practice tests to monitor your improvement.",
                "Seek help from teachers or peers for difficult topics.",
            ]
        })

    if sleep_hours < 6:
        weak_areas.append("Sleep Hours")
        recs.append({
            "area": "Sleep Hours",
            "icon": "moon",
            "suggestions": [
                "Ensure 7–8 hours of quality sleep each night for optimal brain function.",
                "Maintain a consistent sleep and wake schedule every day.",
                "Avoid screens for at least 30 minutes before bedtime.",
                "A well-rested brain retains information more effectively than a tired one.",
            ]
        })

    if predicted >= 85:
        general = ["Excellent work! Maintain your current study routine.",
                   "Challenge yourself with advanced problem sets.",
                   "Consider helping peers — teaching reinforces your own understanding."]
    elif predicted >= 70:
        general = ["You are performing well. Focus on consistency.",
                   "Review any topics where you lose marks most frequently.",
                   "Increase practice test frequency to push into the Excellent range."]
    elif predicted >= 50:
        general = ["Steady improvement is achievable with focused effort.",
                   "Create a structured weekly revision plan covering all subjects.",
                   "Track progress weekly and adjust your study plan accordingly."]
    else:
        general = ["Significant improvement is possible — commit to a daily study plan.",
                   "Consult your teachers to identify and address core weaknesses.",
                   "Start with fundamentals before moving to advanced topics."]

    weekly_plan = [
        {"day": "Monday",    "task": "Review notes from last week; focus on weak subjects."},
        {"day": "Tuesday",   "task": "Practice problems from previous exam papers."},
        {"day": "Wednesday", "task": "Group study or peer discussion on difficult topics."},
        {"day": "Thursday",  "task": "Take a mock test on subjects studied this week."},
        {"day": "Friday",    "task": "Review mock test errors; revise incorrect answers."},
        {"day": "Saturday",  "task": "Light revision and read ahead for next week's topics."},
        {"day": "Sunday",    "task": "Rest and relaxation — recharge for the week ahead."},
    ]

    return {
        "weak_areas":   weak_areas,
        "recommendations": recs,
        "general":      general,
        "weekly_plan":  weekly_plan,
    }

# ── Auth decorator ─────────────────────────────────────────────────────────────
def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "student_id" not in session:
            flash("Please log in to access this page.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated

# ══════════════════════════════════════════════════════════════════════════════
# PUBLIC ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/")
def home():
    return render_template("home.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name     = request.form.get("name", "").strip()
        sid      = request.form.get("student_id", "").strip()
        email    = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        dept     = request.form.get("department", "").strip()
        semester = request.form.get("semester", "").strip()
        yr       = request.form.get("academic_year", "").strip()

        errors = []
        if not all([name, sid, email, password, dept, semester, yr]):
            errors.append("All fields are required.")
        if len(password) < 6:
            errors.append("Password must be at least 6 characters.")
        if "@" not in email:
            errors.append("Invalid email address.")

        if not errors:
            conn = get_db()
            existing = conn.execute(
                "SELECT id FROM students WHERE email=? OR student_id=?", (email, sid)
            ).fetchone()
            if existing:
                errors.append("Email or Student ID already registered.")
            else:
                conn.execute(
                    "INSERT INTO students (name,student_id,email,password,department,semester,academic_year) VALUES (?,?,?,?,?,?,?)",
                    (name, sid, email, hash_password(password), dept, semester, yr)
                )
                conn.commit()
                conn.close()
                flash("Registration successful! Please log in.", "success")
                return redirect(url_for("login"))
            conn.close()

        for e in errors:
            flash(e, "danger")
    return render_template("register.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        identifier = request.form.get("identifier", "").strip()
        password   = request.form.get("password", "")
        conn = get_db()
        student = conn.execute(
            "SELECT * FROM students WHERE (email=? OR student_id=?) AND password=?",
            (identifier.lower(), identifier, hash_password(password))
        ).fetchone()
        conn.close()
        if student:
            session["student_id"]    = student["id"]
            session["student_name"]  = student["name"]
            session["student_sid"]   = student["student_id"]
            flash(f"Welcome back, {student['name']}!", "success")
            return redirect(url_for("dashboard"))
        flash("Invalid credentials. Please try again.", "danger")
    return render_template("login.html")

@app.route("/logout")
def logout():
    session.clear()
    flash("You have been logged out.", "info")
    return redirect(url_for("home"))

# ══════════════════════════════════════════════════════════════════════════════
# PROTECTED ROUTES
# ══════════════════════════════════════════════════════════════════════════════

@app.route("/dashboard")
@login_required
def dashboard():
    sid = session["student_id"]
    conn = get_db()
    preds = conn.execute(
        "SELECT * FROM predictions WHERE student_db_id=? ORDER BY created_at DESC",
        (sid,)
    ).fetchall()
    conn.close()

    total = len(preds)
    latest_score   = preds[0]["predicted_score"] if preds else None
    previous_score = preds[1]["predicted_score"] if len(preds) > 1 else None
    avg_attendance  = round(sum(p["attendance"] for p in preds) / total, 1) if preds else None
    avg_study       = round(sum(p["study_hours"] for p in preds) / total, 1) if preds else None
    avg_sleep       = round(sum(p["sleep_hours"] for p in preds) / total, 1) if preds else None
    performance, _  = classify(latest_score) if latest_score else ("N/A", "secondary")

    chart_labels  = [p["exam_name"] or f"Test {i+1}" for i, p in enumerate(reversed(list(preds)))]
    chart_scores  = [p["predicted_score"] for p in reversed(list(preds))]

    return render_template("dashboard.html",
        student_name=session["student_name"],
        total=total,
        latest_score=latest_score,
        previous_score=previous_score,
        avg_attendance=avg_attendance,
        avg_study=avg_study,
        avg_sleep=avg_sleep,
        performance=performance,
        chart_labels=json.dumps(chart_labels),
        chart_scores=json.dumps(chart_scores),
        recent_preds=list(preds)[:5],
    )

@app.route("/predict", methods=["GET", "POST"])
@login_required
def predict():
    result = None
    if request.method == "POST":
        try:
            study_hours    = float(request.form["study_hours"])
            attendance     = float(request.form["attendance"])
            previous_score = float(request.form["previous_score"])
            sleep_hours    = float(request.form["sleep_hours"])
            exam_name      = request.form.get("exam_name", "").strip() or "Exam"

            # Validate ranges
            errors = []
            if not (0 <= study_hours <= 24):   errors.append("Study Hours must be 0–24.")
            if not (0 <= attendance <= 100):    errors.append("Attendance must be 0–100.")
            if not (0 <= previous_score <= 100):errors.append("Previous Score must be 0–100.")
            if not (0 <= sleep_hours <= 24):    errors.append("Sleep Hours must be 0–24.")

            if errors:
                for e in errors: flash(e, "danger")
                return render_template("predict.html", result=None)

            score = predict_score(study_hours, attendance, previous_score, sleep_hours)
            performance, badge = classify(score)
            recs = build_recommendations(study_hours, attendance, previous_score, sleep_hours, score)

            # Save to DB
            conn = get_db()
            conn.execute(
                """INSERT INTO predictions
                   (student_db_id,exam_name,study_hours,attendance,previous_score,sleep_hours,predicted_score,performance)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (session["student_id"], exam_name, study_hours, attendance,
                 previous_score, sleep_hours, score, performance)
            )
            conn.commit()
            conn.close()

            result = {
                "score": score, "performance": performance, "badge": badge,
                "study_hours": study_hours, "attendance": attendance,
                "previous_score": previous_score, "sleep_hours": sleep_hours,
                "exam_name": exam_name, "recommendations": recs,
            }
        except FileNotFoundError as e:
            flash(str(e), "danger")
        except ValueError:
            flash("Please enter valid numeric values.", "danger")

    return render_template("predict.html", result=result)

@app.route("/whatif")
@login_required
def whatif():
    sid = session["student_id"]
    conn = get_db()
    last = conn.execute(
        "SELECT * FROM predictions WHERE student_db_id=? ORDER BY created_at DESC LIMIT 1",
        (sid,)
    ).fetchone()
    conn.close()
    baseline = dict(last) if last else {
        "study_hours": 10, "attendance": 75,
        "previous_score": 65, "sleep_hours": 7,
        "predicted_score": None,
    }
    return render_template("whatif.html", baseline=baseline)

@app.route("/api/whatif", methods=["POST"])
@login_required
def api_whatif():
    try:
        data = request.get_json()
        sh  = float(data["study_hours"])
        att = float(data["attendance"])
        ps  = float(data["previous_score"])
        slp = float(data["sleep_hours"])
        if not (0<=sh<=24 and 0<=att<=100 and 0<=ps<=100 and 0<=slp<=24):
            return jsonify({"error": "Values out of range"}), 400
        score = predict_score(sh, att, ps, slp)
        perf, badge = classify(score)
        return jsonify({"score": score, "performance": perf, "badge": badge})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route("/analytics")
@login_required
def analytics():
    sid = session["student_id"]
    conn = get_db()
    preds = conn.execute(
        "SELECT * FROM predictions WHERE student_db_id=? ORDER BY created_at",
        (sid,)
    ).fetchall()
    conn.close()

    # Load model metadata
    model_meta = {}
    if os.path.exists(META_PATH):
        with open(META_PATH) as f:
            model_meta = json.load(f)

    # Load test predictions for dataset-level charts
    test_preds_path = os.path.join(BASE_DIR, "models", "test_predictions.csv")
    test_df = pd.read_csv(test_preds_path) if os.path.exists(test_preds_path) else pd.DataFrame()

    def to_list(col):
        return test_df[col].round(2).tolist() if col in test_df.columns else []

    p_list = list(preds)
    total  = len(p_list)
    avg_pred  = round(sum(p["predicted_score"] for p in p_list)/total, 2) if p_list else 0
    highest   = max((p["predicted_score"] for p in p_list), default=0)
    lowest    = min((p["predicted_score"] for p in p_list), default=0)
    avg_att   = round(sum(p["attendance"]  for p in p_list)/total, 1) if p_list else 0
    avg_study = round(sum(p["study_hours"] for p in p_list)/total, 1) if p_list else 0
    avg_sleep = round(sum(p["sleep_hours"] for p in p_list)/total, 1) if p_list else 0

    exc_t, good_t, avg_t = get_thresholds()
    dist = {"Excellent": 0, "Good": 0, "Average": 0, "Needs Improvement": 0}
    for p in p_list:
        perf, _ = classify(p["predicted_score"])
        dist[perf] += 1

    return render_template("analytics.html",
        total=total,
        avg_pred=avg_pred, highest=highest, lowest=lowest,
        avg_att=avg_att, avg_study=avg_study, avg_sleep=avg_sleep,
        dist=json.dumps(dist),
        # student progress
        progress_labels=json.dumps([p["exam_name"] or f"Test {i+1}" for i, p in enumerate(p_list)]),
        progress_scores=json.dumps([p["predicted_score"] for p in p_list]),
        # dataset scatter data
        ds_study =json.dumps(to_list("Study_Hours")),
        ds_att   =json.dumps(to_list("Attendance")),
        ds_prev  =json.dumps(to_list("Previous_Score")),
        ds_sleep =json.dumps(to_list("Sleep_Hours")),
        ds_actual=json.dumps(to_list("Actual")),
        ds_pred  =json.dumps(to_list("Predicted")),
        ds_exam  =json.dumps(to_list("Actual")),
        model_meta=model_meta,
    )

@app.route("/recommendations")
@login_required
def recommendations():
    sid = session["student_id"]
    conn = get_db()
    last = conn.execute(
        "SELECT * FROM predictions WHERE student_db_id=? ORDER BY created_at DESC LIMIT 1",
        (sid,)
    ).fetchone()
    conn.close()
    if not last:
        flash("No predictions yet. Please make a prediction first.", "info")
        return redirect(url_for("predict"))
    recs = build_recommendations(
        last["study_hours"], last["attendance"],
        last["previous_score"], last["sleep_hours"],
        last["predicted_score"]
    )
    perf, badge = classify(last["predicted_score"])
    return render_template("recommendations.html",
        prediction=dict(last), recs=recs, performance=perf, badge=badge)

@app.route("/profile", methods=["GET", "POST"])
@login_required
def profile():
    sid = session["student_id"]
    conn = get_db()
    student = conn.execute("SELECT * FROM students WHERE id=?", (sid,)).fetchone()

    if request.method == "POST":
        action = request.form.get("action")
        if action == "update_profile":
            name = request.form.get("name", "").strip()
            dept = request.form.get("department", "").strip()
            sem  = request.form.get("semester", "").strip()
            yr   = request.form.get("academic_year", "").strip()
            conn.execute(
                "UPDATE students SET name=?, department=?, semester=?, academic_year=? WHERE id=?",
                (name, dept, sem, yr, sid)
            )
            conn.commit()
            session["student_name"] = name
            flash("Profile updated successfully.", "success")
        elif action == "change_password":
            old_pw = request.form.get("old_password", "")
            new_pw = request.form.get("new_password", "")
            if student["password"] != hash_password(old_pw):
                flash("Current password is incorrect.", "danger")
            elif len(new_pw) < 6:
                flash("New password must be at least 6 characters.", "danger")
            else:
                conn.execute("UPDATE students SET password=? WHERE id=?",
                             (hash_password(new_pw), sid))
                conn.commit()
                flash("Password changed successfully.", "success")
        elif action == "update_thresholds":
            try:
                exc  = int(request.form.get("excellent_threshold", 85))
                good = int(request.form.get("good_threshold", 70))
                avg  = int(request.form.get("average_threshold", 50))
                conn.execute("UPDATE settings SET value=? WHERE key='excellent_threshold'", (exc,))
                conn.execute("UPDATE settings SET value=? WHERE key='good_threshold'", (good,))
                conn.execute("UPDATE settings SET value=? WHERE key='average_threshold'", (avg,))
                conn.commit()
                flash("Thresholds updated.", "success")
            except ValueError:
                flash("Please enter valid integer thresholds.", "danger")
        student = conn.execute("SELECT * FROM students WHERE id=?", (sid,)).fetchone()

    exc_t, good_t, avg_t = get_thresholds()
    conn.close()
    return render_template("profile.html",
        student=dict(student),
        exc_t=exc_t, good_t=good_t, avg_t=avg_t)

# ── CSV Upload / Download ─────────────────────────────────────────────────────
@app.route("/upload_csv", methods=["POST"])
@login_required
def upload_csv():
    if "csv_file" not in request.files:
        flash("No file selected.", "danger")
        return redirect(url_for("profile"))
    f = request.files["csv_file"]
    if not f.filename.endswith(".csv"):
        flash("Only CSV files are accepted.", "danger")
        return redirect(url_for("profile"))
    try:
        df = pd.read_csv(f)
        required = {"Study_Hours", "Attendance", "Previous_Score", "Sleep_Hours", "Exam_Score"}
        missing = required - set(df.columns)
        if missing:
            flash(f"Missing columns: {missing}", "danger")
            return redirect(url_for("profile"))
        # Validate ranges
        df = df.dropna(subset=list(required))
        invalid = (
            (df["Study_Hours"] < 0) | (df["Study_Hours"] > 24) |
            (df["Attendance"] < 0) | (df["Attendance"] > 100) |
            (df["Previous_Score"] < 0) | (df["Previous_Score"] > 100) |
            (df["Sleep_Hours"] < 0) | (df["Sleep_Hours"] > 24) |
            (df["Exam_Score"] < 0) | (df["Exam_Score"] > 100)
        )
        df = df[~invalid]
        path = os.path.join(UPLOAD_DIR, "uploaded_dataset.csv")
        df[list(required)].to_csv(path, index=False)
        flash(f"CSV uploaded successfully! {len(df)} valid rows saved.", "success")
    except Exception as e:
        flash(f"Error reading CSV: {e}", "danger")
    return redirect(url_for("profile"))

@app.route("/download_template")
def download_template():
    import io
    content = "Study_Hours,Attendance,Previous_Score,Sleep_Hours,Exam_Score\n"
    content += "8,80,70,7,72\n6,65,55,6,61\n12,90,85,8,78\n"
    buf = io.BytesIO(content.encode())
    buf.seek(0)
    return send_file(buf, as_attachment=True,
                     download_name="student_performance_template.csv",
                     mimetype="text/csv")

# ── Model metadata API ────────────────────────────────────────────────────────
@app.route("/api/model_info")
@login_required
def api_model_info():
    if os.path.exists(META_PATH):
        with open(META_PATH) as f:
            return jsonify(json.load(f))
    return jsonify({"error": "Model metadata not found"}), 404

if __name__ == "__main__":
    app.run(debug=True)
