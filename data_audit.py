"""Data audit: check real Fitbit datasets."""
import pandas as pd
import numpy as np

APR_DIR = "archive/mturkfitbit_export_4.12.16-5.12.16/Fitabase Data 4.12.16-5.12.16"
MAR_DIR = "archive/mturkfitbit_export_3.12.16-4.11.16/Fitabase Data 3.12.16-4.11.16"

print("=" * 60)
print("ORIGINAL APRIL-MAY ACTIVITY (real Fitbit data)")
print("=" * 60)
apr_act = pd.read_csv(f"{APR_DIR}/dailyActivity_merged.csv")
print(f"Shape: {apr_act.shape}")
print(f"Columns: {list(apr_act.columns)}")
print(f"Users: {apr_act['Id'].nunique()}")
print(apr_act.head(3).to_string())
print(apr_act.describe().to_string())

print("\n" + "=" * 60)
print("ORIGINAL APRIL-MAY SLEEP")
print("=" * 60)
apr_sleep = pd.read_csv(f"{APR_DIR}/sleepDay_merged.csv")
print(f"Shape: {apr_sleep.shape}")
print(f"Users: {apr_sleep['Id'].nunique()}")
print(apr_sleep.describe().to_string())

print("\n" + "=" * 60)
print("ORIGINAL APRIL-MAY HEARTRATE (sample)")
print("=" * 60)
apr_hr = pd.read_csv(f"{APR_DIR}/heartrate_seconds_merged.csv", nrows=50000)
print(f"Total rows (first 50k): {len(apr_hr)}")
print(f"Columns: {list(apr_hr.columns)}")
print(f"Users in first 50k: {apr_hr['Id'].nunique()}")
print(apr_hr.head(3).to_string())

print("\n" + "=" * 60)
print("MARCH ACTIVITY")
print("=" * 60)
mar_act = pd.read_csv(f"{MAR_DIR}/dailyActivity_merged.csv")
print(f"Shape: {mar_act.shape}")
print(f"Users: {mar_act['Id'].nunique()}")

print("\n" + "=" * 60)
print("CURRENT dataset/ files vs original")
print("=" * 60)
cur_act = pd.read_csv("dataset/dailyActivity_merged.csv")
print(f"Current dataset/dailyActivity: {cur_act.shape}, users={cur_act['Id'].nunique()}")
print(f"StdDev of SedentaryMinutes: {cur_act['SedentaryMinutes'].std():.2f}")
print(f"StdDev original: {apr_act['SedentaryMinutes'].std():.2f}")
print(f"Mean SedentaryMinutes current: {cur_act['SedentaryMinutes'].mean():.2f}")
print(f"Mean SedentaryMinutes original: {apr_act['SedentaryMinutes'].mean():.2f}")

# Check if current dataset is synthetic
print(f"\nCurrent TotalSteps std: {cur_act['TotalSteps'].std():.2f}")
print(f"Original TotalSteps std: {apr_act['TotalSteps'].std():.2f}")
print(f"Current unique step values: {cur_act['TotalSteps'].nunique()}")
print(f"Original unique step values: {apr_act['TotalSteps'].nunique()}")
print(f"Current Id format: {list(cur_act['Id'].unique()[:5])}")
print(f"Original Id format: {list(apr_act['Id'].unique()[:5])}")
