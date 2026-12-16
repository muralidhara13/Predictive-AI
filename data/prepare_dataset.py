import openpyxl
import csv

wb = openpyxl.load_workbook(r"C:\Users\DELL\.gemini\antigravity\brain\1eb23621-7f11-4b4f-b63d-355a397d26d8\.user_uploaded\media_1794271356904_e9bf919f.xlsx")
ws = wb.active
rows = list(ws.iter_rows(values_only=True))

# Headers: ('Hours_Studied', 'Attendance', None, None, None, 'Sleep_Hours', 'Previous_Scores', 'Exam_Score')
# Map to our required columns: Study_Hours, Attendance, Previous_Score, Sleep_Hours, Exam_Score
# Columns indices: Hours_Studied=0, Attendance=1, Sleep_Hours=5, Previous_Scores=6, Exam_Score=7

with open("data/student_performance.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Study_Hours", "Attendance", "Previous_Score", "Sleep_Hours", "Exam_Score"])
    skipped = 0
    written = 0
    for row in rows[1:]:  # skip header
        study_hours = row[0]
        attendance = row[1]
        sleep_hours = row[5]
        previous_score = row[6]
        exam_score = row[7]
        # Validate all values present
        if any(v is None for v in [study_hours, attendance, sleep_hours, previous_score, exam_score]):
            skipped += 1
            continue
        # Validate ranges
        try:
            sh = float(study_hours)
            att = float(attendance)
            slp = float(sleep_hours)
            ps = float(previous_score)
            es = float(exam_score)
            if not (0 <= sh <= 24 and 0 <= att <= 100 and 0 <= slp <= 24 and 0 <= ps <= 100 and 0 <= es <= 100):
                skipped += 1
                continue
        except:
            skipped += 1
            continue
        writer.writerow([sh, att, ps, slp, es])
        written += 1

print(f"Written: {written}, Skipped: {skipped}")

import pandas as pd
df = pd.read_csv("data/student_performance.csv")
print(df.head())
print(df.describe())
print("Shape:", df.shape)
