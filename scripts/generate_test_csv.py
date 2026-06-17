import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_user_data(user_id, base_date, days, steps_range, sleep_range, hr_range, active_range):
    data = []
    for i in range(days):
        date = (base_date + timedelta(days=i)).strftime('%Y-%m-%d')
        steps = np.random.randint(*steps_range)
        sleep = np.random.randint(*sleep_range)
        hr_mean = np.random.uniform(*hr_range)
        hr_std = np.random.uniform(5, 15)
        very_active = np.random.randint(*active_range)
        
        data.append({
            'Id': user_id,
            'ActivityDate': date,
            'TotalSteps': steps,
            'TotalDistance': steps * 0.0007,
            'Calories': 1500 + steps * 0.05,
            'VeryActiveMinutes': very_active,
            'FairlyActiveMinutes': np.random.randint(10, 30),
            'LightlyActiveMinutes': np.random.randint(100, 300),
            'SedentaryMinutes': 1440 - sleep - very_active - 30 - 200,
            'TotalMinutesAsleep': sleep,
            'TotalTimeInBed': sleep + np.random.randint(10, 30),
            'hr_mean': hr_mean,
            'hr_std': hr_std
        })
    return pd.DataFrame(data)

def main():
    out_dir = "test_csv"
    os.makedirs(out_dir, exist_ok=True)
    base_date = datetime(2024, 1, 1)
    
    # 1. Ideal User
    df_ideal = generate_user_data("ideal_01", base_date, 30, (8000, 12000), (420, 500), (60, 75), (30, 60))
    df_ideal.to_csv(f"{out_dir}/ideal_user.csv", index=False)
    
    # 2. Irregular User
    df_irreg = generate_user_data("irreg_01", base_date, 30, (2000, 15000), (200, 600), (65, 85), (0, 100))
    df_irreg.to_csv(f"{out_dir}/irregular_user.csv", index=False)
    
    # 3. Sedentary User
    df_sed = generate_user_data("sed_01", base_date, 30, (1000, 4000), (350, 450), (75, 90), (0, 10))
    df_sed.to_csv(f"{out_dir}/sedentary_user.csv", index=False)
    
    # 4. Athlete User
    df_ath = generate_user_data("ath_01", base_date, 30, (15000, 25000), (450, 550), (50, 60), (60, 120))
    df_ath.to_csv(f"{out_dir}/athlete_user.csv", index=False)

if __name__ == "__main__":
    main()
