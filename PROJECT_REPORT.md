| | MAHARAJA INSTITUTE OF TECHNOLOGY MYSORE<br>Behind Belawadi, KR Mills, Srirangapatna (T), Mandya-571477<br>DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING (ARTIFICIAL INTELLIGENCE) | |
| :---: | :---: | :---: |

# MINI PROJECT EVALUATION SHEET

**Subject:** Machine Learning (M23BCA501) &nbsp;&nbsp;&nbsp;&nbsp; **Semester:** V

| Academic Year: 2026–27 | Date: |
| :--- | :--- |
| **Project Title:** EduPredict AI: Student Exam Score Prediction & Academic Performance Improvement System | |
| **Name of the Student** | **USN** |
| Muralidhara M | 4MH24CA031 |

### Course Outcome-wise Evaluation

| CO | Course Outcome | Max. Marks | Marks Obtained |
| :---: | :--- | :---: | :---: |
| CO1 | Understand the fundamental concepts of machine learning, its types, applications, and the ethical implications of its use. | 5 | |
| CO2 | Apply data preprocessing techniques and perform exploratory data analysis to prepare data for machine learning algorithms. | 5 | |
| CO3 | Implement unsupervised learning techniques for clustering and dimensionality reduction. | 5 | |
| CO4 | Build, evaluate, and compare supervised learning models for regression and classification tasks. | 5 | |
| CO5 | Analyse and interpret the results of machine learning models and communicate findings effectively. | 5 | |
| | **Total** | **25** | |

**Signature of Course Coordinator**

---

# EDUPREDICT AI: STUDENT EXAM SCORE PREDICTION & ACADEMIC PERFORMANCE IMPROVEMENT SYSTEM

## ABSTRACT

Early identification of student academic risk and actionable study guidance are essential applications of educational data mining and supervised machine learning. This project, **EduPredict AI**, implements and evaluates an end-to-end supervised regression pipeline and full-stack Flask web application that predicts student examination scores (`Exam_Score`, 0–100) from four academic and lifestyle inputs: daily study hours (`Study_Hours`), class attendance percentage (`Attendance`), prior examination score (`Previous_Score`), and daily sleep duration (`Sleep_Hours`).

Using the cleaned dataset of 1,000 student records (`data/student_performance.csv`) partitioned via an 80/20 split (`random_state=42`) into 800 training samples and 200 held-out test samples, four scikit-learn `Pipeline` models combining `StandardScaler` standardization with regression estimators were trained and benchmarked: **Linear Regression**, **Decision Tree Regressor**, **Random Forest Regressor** (100 trees), and **Gradient Boosting Regressor** (100 estimators). On the 200-sample test set, **Linear Regression** achieved the strongest generalization performance with **R² = 0.8004**, **MAE = 4.7711**, **MSE = 34.2310**, and **RMSE = 5.8507**, outperforming Gradient Boosting (**R² = 0.7746**, **RMSE = 6.2164**), Random Forest (**R² = 0.7537**, **RMSE = 6.4994**), and Decision Tree (**R² = 0.5088**, **RMSE = 9.1780**). On the held-out test predictions, 59.0% of estimates fall within ±5 marks and 93.0% fall within ±10 marks, with 72.0% agreement across the four academic performance tiers. The best pipeline (`models/best_model.pkl`) is deployed inside a Flask + SQLite web platform featuring SHA-256 authenticated student accounts, live score prediction, a real-time What-If slider simulator (`/api/whatif`), seven interactive Chart.js analytics visualizations, rule-based personalized study recommendations, configurable tier thresholds, and validated CSV dataset upload.

### Table 1: Executive Summary of Experimental Results

| Study Dimension | Best Model (Linear Regression) | Runner-Up (Gradient Boosting) | Ensemble Baseline (Random Forest) | Single-Tree Baseline (Decision Tree) |
| :--- | :--- | :--- | :--- | :--- |
| **Dataset Split & Features** | 800 Train / 200 Test (4-D Numeric) | 800 Train / 200 Test (4-D Numeric) | 800 Train / 200 Test (4-D Numeric) | 800 Train / 200 Test (4-D Numeric) |
| **Pipeline & Hyperparameters** | `StandardScaler` + `LinearRegression()` | `StandardScaler` + `GradientBoostingRegressor(n_estimators=100, random_state=42)` | `StandardScaler` + `RandomForestRegressor(n_estimators=100, random_state=42)` | `StandardScaler` + `DecisionTreeRegressor(random_state=42)` |
| **Mean Absolute Error (MAE)** | **4.7711** | 5.0407 | 5.1465 | 7.3950 |
| **Mean Squared Error (MSE)** | **34.2310** | 38.6441 | 42.2416 | 84.2350 |
| **Root Mean Squared Error (RMSE)** | **5.8507** | 6.2164 | 6.4994 | 9.1780 |
| **Coefficient of Determination (R²)** | **0.8004** | 0.7746 | 0.7537 | 0.5088 |
| **Test Prediction Accuracy Bands** | 59.0% within ±5 pts; 93.0% within ±10 pts | — | — | — |
| **Deployment Artifact** | Serialized via Joblib (`models/best_model.pkl`) | Evaluated in `train_model.py` | Evaluated in `train_model.py` | Evaluated in `train_model.py` |

---

## CHAPTER 1: INTRODUCTION

This chapter presents the background, problem statement, objectives, and software organization of **EduPredict AI**.

### 1.1 Background and Motivation

Predicting academic outcomes from student behavioral and historical indicators enables early intervention before final examinations take place. Traditional academic advising relies on manual threshold checks and periodic grade reviews, which rarely quantify how combined study habits, attendance regularity, sleep hygiene, and prior performance jointly shape final exam results. Supervised machine learning regression models address this gap by learning continuous input-to-score mappings directly from empirical student records.

However, a standalone regression script provides limited practical value to students unless coupled with an accessible interface. By integrating a serialized `scikit-learn` pipeline into a stateful Flask web application backed by SQLite, students can track exam predictions longitudinally, explore hypothetical habit adjustments through interactive What-If simulation, inspect dataset-wide statistical trends, and receive structured weekly study plans.

### 1.2 Problem Statement and Objectives

The project addresses continuous multi-factor prediction of student examination scores (`Exam_Score` ∈ [0, 100]) from four observable inputs (`Study_Hours`, `Attendance`, `Previous_Score`, `Sleep_Hours`) and translates predictions into actionable academic feedback.

The primary objectives of the study are:
1. **Exploratory Verification & Preprocessing:** Clean and validate student performance records, verify range constraints and duplicate/null absence, and examine feature distributions and Pearson correlations.
2. **Supervised Model Benchmarking:** Construct unified `StandardScaler` + estimator pipelines in `train_model.py` to train and compare four regression algorithms—Linear Regression, Decision Tree Regressor, Random Forest Regressor, and Gradient Boosting Regressor—on an 80/20 train/test split (`random_state=42`).
3. **Model Evaluation & Residual Interpretation:** Evaluate all models using MAE, MSE, RMSE, and R², recover linear feature weights from the selected model, and analyze error tolerances and performance-tier agreement on the held-out test set.
4. **Full-Stack Web Deployment:** Build a responsive Flask web application (`app.py`) with student registration/login, SQLite persistence (`edupredict.db`), score prediction (`/predict`), real-time What-If analysis (`/whatif` & `/api/whatif`), Chart.js analytics (`/analytics`), rule-based study recommendations (`/recommendations`), and profile/threshold/CSV management (`/profile`, `/upload_csv`).

### 1.3 Software Environment and Project Structure

The project is organized into modular Python training/application scripts, dataset preprocessing utilities, serialized model artifacts, a SQLite database, and Bootstrap/Chart.js Jinja2 templates. Key pinned dependencies in `requirements.txt` include `Flask==3.1.2`, `scikit-learn==1.9.1`, `pandas==3.1.1`, `numpy==2.5.4`, `joblib==1.6.0`, `Werkzeug==3.1.3`, and `openpyxl==3.1.5`. The frontend uses Bootstrap 5.3.2, Bootstrap Icons 1.11.3, and Chart.js 4.4.1.

```text
Edupredect AI/
├── app.py                        # Main Flask web application (609 lines, SQLite + ML inference)
├── train_model.py                # ML training, evaluation & Joblib serialization script
├── requirements.txt              # Pinned Python package dependencies
├── edupredict.db                 # SQLite database (students, predictions, settings tables)
├── data/
│   ├── student_performance.csv   # Cleaned training/evaluation dataset (1,000 rows, 5 columns)
│   ├── prepare_dataset.py        # Excel-to-CSV extraction and range-validation script
│   └── uploads/
│       └── uploaded_dataset.csv  # User-uploaded validated CSV dataset
├── models/
│   ├── best_model.pkl            # Serialized winning Pipeline (StandardScaler + LinearRegression)
│   ├── model_metadata.json       # Comparative metrics (MAE, MSE, RMSE, R²) & split metadata
│   └── test_predictions.csv      # Held-out 200-sample actual vs. predicted evaluation dataset
├── static/css/style.css          # Custom dashboard and responsive styling
└── templates/                    # 11 Jinja2 templates (base, layout, home, auth, dashboard, etc.)
```

---

## CHAPTER 2: DATASET DESCRIPTION AND EXPLORATORY DATA ANALYSIS

This chapter examines the structure, statistical distributions, correlation patterns, and preprocessing pipeline applied to `data/student_performance.csv`.

### 2.1 Dataset Specifications and Feature Taxonomy

The active dataset stored in `data/student_performance.csv` contains **1,000 complete student records** across **4 numeric input features** and **1 continuous target variable** (`Exam_Score`). Direct inspection verified **0 missing values** and **0 exact duplicate rows**. An earlier raw Excel ingestion pipeline (`data/prepare_dataset.py`) demonstrated automated column mapping (`Hours_Studied` → `Study_Hours`, `Previous_Scores` → `Previous_Score`) and range filtering (`0–24` hours for study/sleep; `0–100` for attendance and scores).

Table 2 summarizes the schema, valid application input bounds, observed dataset distributions, and Pearson correlations with `Exam_Score` across all 1,000 rows.

### Table 2: Dataset Schema, Descriptive Statistics, and Target Correlations (N = 1,000)

| Feature / Target | Role | App Valid Range | Observed Min – Max | Q1 / Median / Q3 | Mean ± Std. Dev. | Pearson *r* with `Exam_Score` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Study_Hours` | Input Feature | 0 – 24 hrs | 1.0 – 10.0 | 3.0 / 5.0 / 8.0 | 5.39 ± 2.88 | **+0.6093** |
| `Attendance` | Input Feature | 0 – 100 % | 50.1 – 100.0 | 62.3 / 76.3 / 87.8 | 75.33 ± 14.43 | **+0.2709** |
| `Previous_Score` | Input Feature | 0 – 100 pts | 30.0 – 100.0 | 47.0 / 65.0 / 83.0 | 64.90 ± 20.62 | **+0.5540** |
| `Sleep_Hours` | Input Feature | 0 – 24 hrs | 4.0 – 10.0 | 5.0 / 7.0 / 9.0 | 6.93 ± 2.02 | **+0.1916** |
| `Exam_Score` | **Target** | 0 – 100 pts | 30.0 – 100.0 | 55.0 / 65.0 / 74.0 | 64.70 ± 13.19 | 1.0000 |

### 2.2 Correlation Analysis, Target Distribution, and Partitioning Strategy

To verify independence among predictors and assess multicollinearity risk prior to linear modeling, the full 5 × 5 Pearson correlation matrix was computed over `data/student_performance.csv` (Table 3). Pairwise correlations between the four input features remain near zero (`|r| ≤ 0.0507`), confirming negligible multicollinearity and establishing that each predictor contributes largely orthogonal information toward `Exam_Score`. Specifically, `Study_Hours` (`r = 0.6093`) and `Previous_Score` (`r = 0.5540`) exhibit the strongest positive linear associations with `Exam_Score`, followed by `Attendance` (`r = 0.2709`) and `Sleep_Hours` (`r = 0.1916`).

### Table 3: Full 5 × 5 Pearson Correlation Matrix (N = 1,000)

| Variable | `Study_Hours` | `Attendance` | `Previous_Score` | `Sleep_Hours` | `Exam_Score` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Study_Hours` | 1.0000 | 0.0065 | -0.0383 | 0.0071 | **0.6093** |
| `Attendance` | 0.0065 | 1.0000 | 0.0308 | -0.0107 | **0.2709** |
| `Previous_Score` | -0.0383 | 0.0308 | 1.0000 | 0.0507 | **0.5540** |
| `Sleep_Hours` | 0.0071 | -0.0107 | 0.0507 | 1.0000 | **0.1916** |
| `Exam_Score` | **0.6093** | **0.2709** | **0.5540** | **0.1916** | 1.0000 |

Using the application's default performance tier thresholds (`Excellent ≥ 85`, `Good ≥ 70`, `Average ≥ 50`, `Needs Improvement < 50`), the 1,000 records span **70 Excellent (7.0%)**, **306 Good (30.6%)**, **489 Average (48.9%)**, and **135 Needs Improvement (13.5%)** students (Figure 1).

```mermaid
xychart-beta
    title "Exam_Score Performance Tier Distribution (N = 1,000)"
    x-axis ["Excellent (>=85)", "Good (70-84.9)", "Average (50-69.9)", "Needs Improvement (<50)"]
    y-axis "Number of Students" 0 --> 550
    bar [70, 306, 489, 135]
```
*Figure 1: Distribution of `Exam_Score` across the four default academic performance tiers (N = 1,000).*

For unbiased evaluation, `train_model.py` removes any duplicate or missing rows (`drop_duplicates`, `dropna`) and partitions the 1,000 samples via `train_test_split(X, y, test_size=0.2, random_state=42)` into **800 training samples** and **200 test samples**.

---

## CHAPTER 3: METHODOLOGY AND SYSTEM ARCHITECTURE

This chapter describes the end-to-end ML and web architecture, preprocessing pipeline, supervised regression algorithms, and evaluation/recommendation framework.

### 3.1 End-to-End System Architecture

As illustrated in Figure 2, EduPredict AI consists of two tightly coupled layers: an **offline ML training pipeline** (`train_model.py`) and an **online Flask inference and analytics application** (`app.py`). During offline training, raw CSV data is cleaned, split 80/20, standardized inside `Pipeline([('scaler', StandardScaler()), ('model', estimator)])`, benchmarked across four regressors, and persisted as `models/best_model.pkl`, `models/model_metadata.json`, and `models/test_predictions.csv`. At runtime, the Flask server loads `best_model.pkl`, validates user inputs, computes clipped `[0, 100]` exam score predictions, stores student history in SQLite (`edupredict.db`), drives real-time What-If slider updates via JSON API, renders Chart.js visualizations, and generates personalized study plans.

```mermaid
flowchart TD
    A["Dataset: data/student_performance.csv (1,000 Rows, 4 Features + Target)"] --> B["Data Cleaning & 80/20 Split (800 Train / 200 Test, random_state=42)"]
    B --> C["scikit-learn Pipeline: StandardScaler (Zero Mean, Unit Variance)"]
    C --> D1["Linear Regression"]
    C --> D2["Decision Tree Regressor"]
    C --> D3["Random Forest Regressor (100 Trees)"]
    C --> D4["Gradient Boosting Regressor (100 Estimators)"]
    D1 & D2 & D3 & D4 --> E["Evaluation on 200 Test Samples (MAE, MSE, RMSE, R2; Clipped 0-100)"]
    E --> F["Persist Best Model (best_model.pkl), model_metadata.json & test_predictions.csv"]
    F --> G["Flask Web App (app.py) + SQLite DB (edupredict.db)"]
    G --> H1["/predict: Score Prediction & DB Logging"]
    G --> H2["/whatif & /api/whatif: Live Slider Simulation"]
    G --> H3["/analytics: 7 Chart.js Plots & Model Metrics"]
    G --> H4["/recommendations: Rule-Based Weak Areas & Weekly Plan"]
```
*Figure 2: End-to-end ML training, evaluation, persistence, and Flask web application architecture.*

### 3.2 Feature Standardization and Supervised Regression Formulations

Each candidate model is wrapped in a `scikit-learn` `Pipeline` with `StandardScaler()`, which fits per-feature training means $\mu_j$ and standard deviations $\sigma_j$ solely on the 800 training rows and transforms inputs as $z_j = (x_j - \mu_j) / \sigma_j$. Predictions are bounded to valid exam percentages via $\hat{y} = \text{clip}(\tilde{y}, 0, 100)$. Four distinct model families are evaluated:

1. **Linear Regression (Ordinary Least Squares):** Models the target as a global hyperplane $\hat{y} = \beta_0 + \sum_{j=1}^{4} \beta_j z_j$ minimizing the residual sum of squares $\sum_{i=1}^{n} (y_i - \hat{y}_i)^2$. It offers low variance, deterministic analytical weights, and sub-millisecond inference.
2. **Decision Tree Regressor (`random_state=42`):** Recursively partitions the 4-D feature space using axis-aligned splits that minimize node MSE. Without depth regularization, single trees capture non-linear interactions at the risk of high variance and staircase step predictions.
3. **Random Forest Regressor (`n_estimators=100, random_state=42`):** Trains an ensemble of 100 decorrelated regression trees on bootstrap resamples and averages their outputs to reduce variance relative to a single decision tree.
4. **Gradient Boosting Regressor (`n_estimators=100, random_state=42`):** Sequentially fits 100 shallow trees onto negative pseudo-residuals of the squared-error loss, incrementally reducing training bias.

### 3.3 Evaluation Metrics and Recommendation Framework

Models are compared on the held-out test set ($N = 200$) across four standard regression metrics:
- **Mean Absolute Error (MAE):** $\frac{1}{N}\sum_{i=1}^{N} |y_i - \hat{y}_i|$ (average error magnitude in exam marks).
- **Mean Squared Error (MSE) & Root Mean Squared Error (RMSE):** $\text{MSE} = \frac{1}{N}\sum_{i=1}^{N} (y_i - \hat{y}_i)^2$ and $\text{RMSE} = \sqrt{\text{MSE}}$ (penalizes large prediction errors).
- **Coefficient of Determination (R²):** $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ (proportion of exam score variance explained).

Beyond numeric prediction, `app.py` maps predicted scores into four admin-configurable performance tiers (`Excellent ≥ 85`, `Good ≥ 70`, `Average ≥ 50`, `Needs Improvement < 50`) stored in SQLite's `settings` table. The `build_recommendations()` engine flags weak areas whenever `study_hours < 6`, `attendance < 75%`, `previous_score < 60`, or `sleep_hours < 6`, pairing targeted interventions (such as Pomodoro blocks and past-paper practice) with tier-specific advice and a structured 7-day study timetable.

---

## CHAPTER 4: IMPLEMENTATION AND EXPERIMENTAL RESULTS

This chapter reports the empirical performance of all four regression pipelines on the 800/200 split, analyzes the learned Linear Regression parameters and test-set residuals, and details the deployed web modules.

### 4.1 Model Training and Comparative Regression Results

Running `train_model.py` on the 1,000-row cleaned dataset (800 training / 200 test samples) produced the evaluation metrics persisted in `models/model_metadata.json` and summarized in Table 4 and Figure 3.

### Table 4: Comparative Regression Performance on Held-Out Test Set (N = 200)

| Model | MAE (Marks) | MSE (Marks²) | RMSE (Marks) | R² Score | Rank |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Linear Regression (Best)** | **4.7711** | **34.2310** | **5.8507** | **0.8004** | **1** |
| **Gradient Boosting Regressor** | 5.0407 | 38.6441 | 6.2164 | 0.7746 | 2 |
| **Random Forest Regressor** | 5.1465 | 42.2416 | 6.4994 | 0.7537 | 3 |
| **Decision Tree Regressor** | 7.3950 | 84.2350 | 9.1780 | 0.5088 | 4 |

```mermaid
xychart-beta
    title "Model Comparison: RMSE (Lower is Better) vs R2 x 10 (Higher is Better)"
    x-axis ["Linear Reg", "Gradient Boost", "Random Forest", "Decision Tree"]
    y-axis "Metric Value" 0 --> 10
    bar [5.85, 6.22, 6.50, 9.18]
    line [8.00, 7.75, 7.54, 5.09]
```
*Figure 3: Visual comparison of test-set RMSE (bars, marks) and scaled R² × 10 (line) across the four regression pipelines.*

**Linear Regression** achieved the best accuracy across every metric (`R² = 0.8004`, `MAE = 4.7711`, `RMSE = 5.8507`), explaining **80.04%** of the variance in held-out exam scores. Gradient Boosting ranked second (`R² = 0.7746`, `+0.3657` RMSE vs. Linear Regression), followed by Random Forest (`R² = 0.7537`, `+0.6487` RMSE). The unpruned Decision Tree suffered severe overfitting (`R² = 0.5088`, `RMSE = 9.1780`), confirming that greedy axis-aligned splits degrade generalization on smooth additive relationships with 800 training points.

### 4.2 Best Model Analysis: Learned Weights and Test Residual Diagnostics

Because `models/best_model.pkl` is a `StandardScaler` + `LinearRegression` pipeline whose 200 test predictions in `models/test_predictions.csv` lie strictly within `[36.32, 95.60]` (zero boundary clipping), exact ordinary least squares reconstruction on `test_predictions.csv` recovers the underlying raw-feature linear equation (maximum reconstruction discrepancy `0.0053` due to 2-decimal CSV rounding):

$$\widehat{\text{Exam\_Score}} = 1.1149 + 2.9055 \cdot \text{Study\_Hours} + 0.2271 \cdot \text{Attendance} + 0.3616 \cdot \text{Previous\_Score} + 1.0677 \cdot \text{Sleep\_Hours}$$

Each additional daily study hour adds **+2.91 marks** holding other inputs constant, each additional hour of sleep adds **+1.07 marks**, each extra prior exam mark adds **+0.36 marks**, and each 1% attendance increase adds **+0.23 marks**.

Diagnostic evaluation across the 200 held-out test records (`models/test_predictions.csv`) yields:
- **Test Mean & Distribution:** Actual test mean = `64.26 ± 13.13` (range `30.0–95.0`); Predicted test mean = `64.55 ± 12.14` (range `36.32–95.60`).
- **Residual Behavior:** Mean residual = `-0.2923` marks (near-zero bias), residual std. dev. = `5.8581`, min/max residual = `[-14.75, +14.84]`, Pearson correlation between Actual and Predicted = **`0.8954`**.
- **Error Tolerance Bands:** Median absolute error = **`3.89` marks**; 90th-percentile absolute error = `9.79` marks; **`118 / 200` (59.0%)** of predictions lie within **±5 marks**, and **`186 / 200` (93.0%)** lie within **±10 marks**.
- **Tier Classification Agreement:** Applying the default four-tier thresholds (`85 / 70 / 50`) to both actual and predicted test scores produces **`144 / 200` (72.0%)** exact tier agreement.

### 4.3 Web Application Implementation and Functional Verification

The Flask application (`app.py`) exposes public and `@login_required`-protected routes backed by three SQLite tables (`students`, `predictions`, `settings`). Table 5 summarizes the implemented routes and capabilities.

### Table 5: Summary of Implemented Flask Web Modules and Endpoints (`app.py`)

| Module / Route | HTTP Methods | Auth | Core Functionality & Implementation Details |
| :--- | :---: | :---: | :--- |
| `/` (`home`) | GET | Public | Landing page detailing system workflow and 6 core platform features. |
| `/register`, `/login`, `/logout` | GET, POST | Public | Student registration/login with SHA-256 password hashing (`hash_password`), duplicate ID/email checks, and Flask session management. |
| `/dashboard` | GET | Protected | Summary KPIs (latest score, previous score, avg attendance/study/sleep, total predictions), Chart.js progress line chart, recent 5 predictions table, and performance badge. |
| `/predict` | GET, POST | Protected | Server- and client-validated 4-input prediction form; invokes `best_model.pkl`, logs prediction to `predictions` table, and summarizes weak areas. |
| `/whatif`, `/api/whatif` | GET / POST | Protected | Interactive range sliders initialized to the student's latest prediction; fetches real-time JSON estimates and renders Baseline vs. Simulated bar comparison. |
| `/analytics` | GET | Protected | Displays 7 Chart.js visualizations: model R²/RMSE bar chart + metrics table, student score trend, tier doughnut chart, 4 test-set feature scatter plots, and Actual vs. Predicted scatter plot. |
| `/recommendations` | GET | Protected | Rule-based weak-area detection (`Study_Hours < 6`, `Attendance < 75`, `Previous_Score < 60`, `Sleep_Hours < 6`), tailored advice, progress bars, and 7-day study plan. |
| `/profile`, `/upload_csv`, `/download_template` | GET, POST | Protected | Profile editing, password updates, customizable `Excellent`/`Good`/`Average` thresholds in SQLite, CSV template download, and schema/range-validated CSV upload. |

---

## CHAPTER 5: COMPARATIVE ANALYSIS AND DISCUSSION

This chapter synthesizes the algorithmic trade-offs, feature-sensitivity findings, and practical deployment considerations observed across the study.

### 5.1 Linear vs. Tree-Based & Ensemble Models

Although tree ensembles often outperform linear models on complex non-linear interactions, **Linear Regression decisively beat all three tree-based competitors** on this dataset (`R² = 0.8004` vs. `0.7746` for Gradient Boosting and `0.7537` for Random Forest). The underlying reason lies in the data-generating structure established in Chapter 2: the four predictors have near-zero inter-feature correlations (`|r| ≤ 0.0507`) and contribute smoothly and additively to `Exam_Score`. Because decision trees approximate smooth diagonal hyperplanes using axis-aligned step functions, a single unpruned `DecisionTreeRegressor` overfits local training noise (`RMSE = 9.1780`, `R² = 0.5088`), and even 100-tree ensembles lose precision when interpolating continuous linear slopes across sparse regions of a 4-D box with 800 training samples. Linear Regression also delivers exact coefficient transparency and constant-time $O(d)$ inference for real-time slider updates in `/api/whatif`.

### 5.2 Feature Impact, Residual Diagnostics, and Interpretability

Comparing correlation magnitudes with recovered regression slopes highlights both statistical strength and practical sensitivity:
- **Dominant Drivers (`Study_Hours` and `Previous_Score`):** Together, these two features exhibit the highest correlations (`0.6093` and `0.5540`) and drive the largest share of score variance. Raising daily study time from 4 hours to 8 hours shifts predicted score by `+11.62` marks.
- **Secondary Modifiers (`Attendance` and `Sleep_Hours`):** Attendance (`+0.2271` per %) and sleep (`+1.0677` per hr) provide consistent positive contributions; improving attendance from 65% to 90% corresponds to `+5.68` marks, while increasing sleep from 5 to 8 hours adds `+3.20` marks.
- **Unexplained Variance (~20%):** The residual standard deviation (`5.86` marks) reflects unmodeled factors absent from the 4-feature schema—such as subject difficulty, teaching quality, test anxiety, study quality, socioeconomic context, and exam-day variance.

### 5.3 Deployment Readiness, Security, and Limitations

The Flask platform enforces input range bounds on both client forms (`predict.html`) and server endpoints (`app.py`), uses parameterized SQLite queries to prevent SQL injection, isolates per-student prediction histories via `@login_required`, and includes explicit disclaimers on the What-If and Recommendations views clarifying that predictions represent statistical associations rather than causal guarantees.

At the same time, four practical boundaries should be noted for production readiness:
1. **Static Training Loop:** `upload_csv` validates and stores `data/uploads/uploaded_dataset.csv`, but re-training requires running `train_model.py` externally rather than triggering automated in-app re-training.
2. **Domain Scope of Training Data:** Training inputs span `Study_Hours` ∈ `[1, 10]`, `Attendance` ∈ `[50.1, 100]`, `Previous_Score` ∈ `[30, 100]`, and `Sleep_Hours` ∈ `[4, 10]`; entering extreme values such as `Study_Hours = 24` extrapolates linearly beyond observed training support.
3. **Password Hashing & Secret Key:** `app.py` currently uses unsalted SHA-256 (`hashlib.sha256`) and a per-process random `secrets.token_hex(32)` key; production deployment should upgrade to `werkzeug.security.generate_password_hash` (PBKDF2/scrypt) and a persistent environment-configured secret key.
4. **Documentation Sync:** Earlier project notes in `README.md` reference a 5,145-row dataset (`R² = 0.4828`), whereas the active repository artifacts (`data/student_performance.csv` and `models/model_metadata.json`) reflect the current 1,000-row dataset (`800/200` split, `R² = 0.8004`).

---

## CHAPTER 6: CONCLUSION AND FUTURE SCOPE

### 6.1 Conclusion

**EduPredict AI** demonstrates an end-to-end machine learning workflow from data validation and model benchmarking to interactive web deployment. Across 1,000 cleaned student performance records partitioned 80/20 into 800 training and 200 test samples, **StandardScaler + Linear Regression** emerged as the top-performing model (`MAE = 4.7711`, `RMSE = 5.8507`, `R² = 0.8004`), outperforming Gradient Boosting (`R² = 0.7746`), Random Forest (`R² = 0.7537`), and Decision Tree (`R² = 0.5088`). The selected linear model achieves 93.0% prediction accuracy within ±10 marks and powers a complete Flask + SQLite student portal offering prediction logging, real-time What-If simulation, 7 interactive Chart.js analytics charts, personalized study recommendations, and configurable performance thresholds.

### 6.2 Future Scope

1. **Automated Re-Training & Cross-Validation:** Integrate k-fold cross-validation, Ridge/Lasso/ElasticNet regularization tuning, and an admin re-training trigger directly from uploaded CSV datasets.
2. **Expanded Feature Engineering:** Incorporate richer academic and behavioral features (assignment completion rate, mock quiz scores, extracurricular load, and subject-wise difficulty) to reduce the remaining 19.96% unexplained variance.
3. **Explainable AI (SHAP / Feature Contributions):** Display per-prediction feature contribution breakdowns on `/predict` and `/whatif` so students see exact point attributions for each input.
4. **Production Security & Cloud Deployment:** Migrate password hashing to salted `scrypt`/`bcrypt`, add CSRF protection (`Flask-WTF`), externalize configuration via environment variables, and containerize for cloud hosting.

---

## REFERENCES

[1] Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.

[2] Grinberg, M. (2018). *Flask Web Development: Developing Web Applications with Python* (2nd ed.). O'Reilly Media.

[3] Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.

[4] Friedman, J. H. (2001). Greedy Function Approximation: A Gradient Boosting Machine. *Annals of Statistics*, 29(5), 1189–1232.

[5] James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning: with Applications in Python/R* (2nd ed.). Springer.

[6] McKinney, W. (2010). Data Structures for Statistical Computing in Python (pandas). *Proceedings of the 9th Python in Science Conference*, 56–61.

[7] Harris, C. R., Millman, K. J., van der Walt, S. J., et al. (2020). Array Programming with NumPy. *Nature*, 585, 357–362.

[8] Romero, C., & Ventura, S. (2020). Educational Data Mining and Learning Analytics: An Updated Survey. *Wiley Interdisciplinary Reviews: Data Mining and Knowledge Discovery*, 10(3), e1355.
