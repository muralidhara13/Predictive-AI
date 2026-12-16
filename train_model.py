import pandas as pd
import numpy as np
import joblib
import json
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Load Dataset ──────────────────────────────────────────────────────────────
print("Loading dataset...")
df = pd.read_csv("data/student_performance.csv")
print(f"Dataset shape: {df.shape}")
print(df.head())

# Remove duplicates
df.drop_duplicates(inplace=True)
df.dropna(inplace=True)
print(f"After cleaning: {df.shape}")

# ── Features & Target ─────────────────────────────────────────────────────────
FEATURES = ["Study_Hours", "Attendance", "Previous_Score", "Sleep_Hours"]
TARGET   = "Exam_Score"

X = df[FEATURES]
y = df[TARGET]

# ── Train / Test Split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")

# ── Model Definitions ─────────────────────────────────────────────────────────
models = {
    "Linear Regression":         LinearRegression(),
    "Decision Tree Regressor":   DecisionTreeRegressor(random_state=42),
    "Random Forest Regressor":   RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=100, random_state=42),
}

results = {}
best_model_name  = None
best_r2          = -np.inf
best_pipeline    = None

# ── Train & Evaluate ─────────────────────────────────────────────────────────
print("\nTraining models...")
for name, model in models.items():
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model",  model),
    ])
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    y_pred = np.clip(y_pred, 0, 100)

    mae  = mean_absolute_error(y_test, y_pred)
    mse  = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_test, y_pred)

    results[name] = {
        "MAE":  round(float(mae),  4),
        "MSE":  round(float(mse),  4),
        "RMSE": round(float(rmse), 4),
        "R2":   round(float(r2),   4),
    }
    print(f"  {name}: MAE={mae:.4f}, RMSE={rmse:.4f}, R²={r2:.4f}")

    if r2 > best_r2:
        best_r2         = r2
        best_model_name = name
        best_pipeline   = pipeline

print(f"\nBest model: {best_model_name} (R²={best_r2:.4f})")

# ── Save Artifacts ────────────────────────────────────────────────────────────
os.makedirs("models", exist_ok=True)
joblib.dump(best_pipeline, "models/best_model.pkl")
print("Saved models/best_model.pkl")

meta = {
    "best_model":  best_model_name,
    "features":    FEATURES,
    "target":      TARGET,
    "results":     results,
    "train_size":  len(X_train),
    "test_size":   len(X_test),
    "best_r2":     round(best_r2, 4),
}
with open("models/model_metadata.json", "w") as f:
    json.dump(meta, f, indent=2)
print("Saved models/model_metadata.json")

# Save a few actual vs predicted rows for analytics
pred_df = X_test.copy()
pred_df["Actual"]    = y_test.values
pred_df["Predicted"] = np.clip(best_pipeline.predict(X_test), 0, 100).round(2)
pred_df.to_csv("models/test_predictions.csv", index=False)
print("Saved models/test_predictions.csv")
print("\nAll model metrics:")
for n, m in results.items():
    print(f"  {n}: {m}")
