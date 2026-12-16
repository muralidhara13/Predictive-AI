# EduPredict AI
### Student Exam Score Prediction & Academic Performance Improvement System

A complete, responsive Machine Learning web application that predicts student exam scores using **four input features** and provides personalized study recommendations.

---

## Project Structure

```
Edupredect AI/
├── app.py                      # Main Flask application
├── train_model.py              # ML training script
├── requirements.txt
├── edupredict.db               # SQLite database (auto-created)
│
├── data/
│   ├── student_performance.csv # Cleaned dataset (5145 rows)
│   ├── prepare_dataset.py      # Dataset preparation script
│   └── uploads/                # User-uploaded CSVs
│
├── models/
│   ├── best_model.pkl          # Trained ML pipeline (Joblib)
│   ├── model_metadata.json     # Metrics for all 4 models
│   └── test_predictions.csv   # Test set predictions for analytics
│
├── static/css/
│   └── style.css
│
└── templates/
    ├── base.html
    ├── layout.html             # Sidebar layout for dashboard pages
    ├── home.html
    ├── login.html
    ├── register.html
    ├── dashboard.html
    ├── predict.html
    ├── whatif.html
    ├── analytics.html
    ├── recommendations.html
    └── profile.html
```

---

## ML Features

| Input Feature  | Range | Description                    |
|---------------|-------|--------------------------------|
| Study_Hours   | 0–24  | Daily study hours              |
| Attendance    | 0–100 | Class attendance percentage    |
| Previous_Score| 0–100 | Score in last exam             |
| Sleep_Hours   | 0–24  | Daily sleep hours              |
| **Exam_Score**| 0–100 | **Target variable**            |

**Dataset:** Provided Excel file (6607 rows → 5145 valid rows after cleaning).  
**Column mapping:** `Hours_Studied → Study_Hours`, `Previous_Scores → Previous_Score`.

### Models Trained
| Model                      | MAE    | RMSE   | R²     |
|---------------------------|--------|--------|--------|
| Linear Regression ⭐ Best  | 1.4829 | 2.8979 | 0.4828 |
| Decision Tree Regressor   | 2.1199 | 3.8517 | 0.0863 |
| Random Forest Regressor   | 1.6627 | 3.0644 | 0.4216 |
| Gradient Boosting Regressor| 1.5337 | 2.9371 | 0.4687 |

---

## Installation & Setup

```bash
# 1. Navigate to the project folder
cd "C:\Users\DELL\OneDrive\Desktop\Edupredect AI"

# 2. Install dependencies
python -m pip install -r requirements.txt

# 3. (If not already trained) Train the ML models
python train_model.py

# 4. Run the Flask application
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## Pages

| Page                | URL               | Description                                |
|--------------------|-------------------|--------------------------------------------|
| Home               | `/`               | Landing page with features overview        |
| Register           | `/register`       | Student account creation                   |
| Login              | `/login`          | Student sign-in                            |
| Dashboard          | `/dashboard`      | Stats, progress chart, recent predictions  |
| Predict Score      | `/predict`        | Enter 4 inputs → ML prediction             |
| What-If Analysis   | `/whatif`         | Interactive sliders for scenario testing   |
| Analytics          | `/analytics`      | 7 Chart.js graphs + model comparison       |
| Recommendations    | `/recommendations`| Personalized study plan                    |
| Profile & Settings | `/profile`        | Edit profile, password, thresholds, CSV    |

---

## Security

- Passwords hashed with SHA-256
- Flask session protection
- Parameterized SQLite queries (no SQL injection)
- Input validation on both frontend and backend
- Students access only their own records

---

## CSV Upload Format

Download the template at `/download_template`. Required columns:

```
Study_Hours,Attendance,Previous_Score,Sleep_Hours,Exam_Score
8,80,70,7,72
```
