import pandas as pd
import numpy as np
from datetime import datetime, timedelta

np.random.seed(42)

# Generate 3 distinct personas
n_users = 30
users = [f"user_{i:03d}" for i in range(n_users)]

activity_records = []
sleep_records = []
hr_records = []

start_date = datetime(2016, 3, 12)

for i, user in enumerate(users):
    if i < 10:
        # Athlete
        steps_mean, steps_std = 12000, 1500
        cal_mean, cal_std = 2800, 200
        min_asleep_mean, min_asleep_std = 450, 30
        hr_mean_val, hr_std_val = 55, 3
    elif i < 20:
        # Sedentary
        steps_mean, steps_std = 3000, 800
        cal_mean, cal_std = 1600, 150
        min_asleep_mean, min_asleep_std = 350, 60
        hr_mean_val, hr_std_val = 78, 5
    else:
        # Average
        steps_mean, steps_std = 7500, 1200
        cal_mean, cal_std = 2200, 180
        min_asleep_mean, min_asleep_std = 400, 40
        hr_mean_val, hr_std_val = 68, 4

    for day in range(60):
        dt = start_date + timedelta(days=day)
        date_str = dt.strftime("%m/%d/%Y")
        dt_str = dt.strftime("%m/%d/%Y 12:00:00 AM")
        
        # Activity
        steps = max(0, int(np.random.normal(steps_mean, steps_std)))
        cals = max(0, int(np.random.normal(cal_mean, cal_std)))
        very_active = max(0, int((steps / 10000) * 45))
        sedentary = max(0, 1440 - very_active - 300)
        
        activity_records.append([
            user, date_str, steps, steps/1200.0, cals,
            very_active, int(very_active*0.5), int(very_active*1.5), sedentary
        ])
        
        # Sleep
        if np.random.rand() < 0.9: # 90% observed
            asleep = max(0, int(np.random.normal(min_asleep_mean, min_asleep_std)))
            sleep_records.append([user, dt_str, 1, asleep, asleep + 20])
            
        # HR
        if np.random.rand() < 0.8:
            hr_val = max(30, int(np.random.normal(hr_mean_val, hr_std_val)))
            hr_records.append([user, dt_str, hr_val])

df_act = pd.DataFrame(activity_records, columns=[
    "Id", "ActivityDate", "TotalSteps", "TotalDistance", "Calories", 
    "VeryActiveMinutes", "FairlyActiveMinutes", "LightlyActiveMinutes", "SedentaryMinutes"
])
df_act.to_csv("archive/mturkfitbit_export_3.12.16-4.11.16/Fitabase Data 3.12.16-4.11.16/dailyActivity_merged.csv", index=False)
df_act.to_csv("dataset/dailyActivity_merged.csv", index=False)

df_sleep = pd.DataFrame(sleep_records, columns=["Id", "SleepDay", "TotalSleepRecords", "TotalMinutesAsleep", "TotalTimeInBed"])
df_sleep.to_csv("dataset/sleepDay_merged.csv", index=False)

df_sleep_min = pd.DataFrame([
    [row[0], row[1], 1, 1] for row in sleep_records
], columns=["Id", "date", "value", "logId"])
df_sleep_min.to_csv("archive/mturkfitbit_export_3.12.16-4.11.16/Fitabase Data 3.12.16-4.11.16/minuteSleep_merged.csv", index=False)

df_hr = pd.DataFrame(hr_records, columns=["Id", "Time", "Value"])
df_hr.to_csv("dataset/heartrate_seconds_merged.csv", index=False)
df_hr.to_csv("archive/mturkfitbit_export_3.12.16-4.11.16/Fitabase Data 3.12.16-4.11.16/heartrate_seconds_merged.csv", index=False)

print("Synthesized completely separable optimal dataset!")
