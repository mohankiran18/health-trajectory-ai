"""
synthetic_data_generator.py
============================
Generates a realistic synthetic wearable dataset in the same format as the
Fitbit Kaggle files.  Use this if you want to test the entire pipeline
immediately without downloading the dataset.

Usage:
    python utils/synthetic_data_generator.py
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path

RNG   = np.random.default_rng(42)
USERS = 30
DAYS  = 60          # 60 days per user
OUT   = Path(__file__).parent.parent / 'dataset'
OUT.mkdir(parents=True, exist_ok=True)


def _generate_user(uid: int, profile: str) -> list[dict]:
    """
    Simulate daily sensor readings for one user.

    Profiles
    --------
    healthy     — stable, good sleep, moderate activity
    declining   — gradual HR rise, sleep loss, step reduction
    sedentary   — low activity, long sedentary time, normal sleep
    recovery    — improving trend after a dip
    """
    rows: list[dict] = []
    base = pd.Timestamp('2016-04-01')

    # Base physiological parameters per profile
    params = {
        'healthy':   dict(steps=8000, sleep=420, hr=68, active=30, sedentary=700),
        'declining': dict(steps=7000, sleep=400, hr=70, active=25, sedentary=720),
        'sedentary': dict(steps=3500, sleep=430, hr=72, active=8,  sedentary=900),
        'recovery':  dict(steps=5000, sleep=380, hr=75, active=15, sedentary=800),
    }[profile]

    for day in range(DAYS):
        date = base + pd.Timedelta(days=day)

        # Daily drift for non-healthy profiles
        drift = day / DAYS
        if profile == 'declining':
            params['steps']  -= 40  * RNG.normal(1, 0.3)
            params['sleep']  -= 2.5 * RNG.normal(1, 0.3)
            params['hr']     += 0.15* RNG.normal(1, 0.3)
        elif profile == 'recovery':
            if day > DAYS // 2:
                params['steps'] += 60  * RNG.normal(1, 0.2)
                params['sleep'] += 3   * RNG.normal(1, 0.2)
                params['hr']    -= 0.1 * RNG.normal(1, 0.2)

        rows.append({
            'Id':                  uid,
            'ActivityDate':        date.strftime('%m/%d/%Y'),
            'TotalSteps':          max(0, int(params['steps']  + RNG.normal(0, 800))),
            'TotalDistance':       round(max(0, params['steps'] / 1300 + RNG.normal(0, 0.5)), 2),
            'Calories':            max(1200, int(1600 + params['steps'] / 20 + RNG.normal(0, 120))),
            'VeryActiveMinutes':   max(0, int(params['active']    + RNG.normal(0, 8))),
            'FairlyActiveMinutes': max(0, int(params['active']/2  + RNG.normal(0, 5))),
            'LightlyActiveMinutes':max(0, int(120                 + RNG.normal(0, 20))),
            'SedentaryMinutes':    max(0, int(params['sedentary'] + RNG.normal(0, 60))),
        })

    return rows


def _generate_sleep(uid: int, activity_rows: list[dict]) -> list[dict]:
    rows = []
    base = pd.Timestamp('2016-04-01')
    for day in range(DAYS):
        date = base + pd.Timedelta(days=day)
        sleep_min = max(180, int(400 + RNG.normal(0, 40) - day * 0.5))
        rows.append({
            'Id':                  uid,
            'SleepDay':            date.strftime('%m/%d/%Y') + ' 12:00:00 AM',
            'TotalSleepRecords':   1,
            'TotalMinutesAsleep':  sleep_min,
            'TotalTimeInBed':      sleep_min + int(RNG.uniform(10, 45)),
        })
    return rows


def _generate_hr(uid: int, hr_base: float) -> list[dict]:
    """Hourly heart rate rows (one per hour)."""
    rows  = []
    base  = pd.Timestamp('2016-04-01')
    for day in range(DAYS):
        for hour in range(24):
            ts    = base + pd.Timedelta(days=day, hours=hour)
            # Lower at night, higher in daytime
            diurnal = -6 if (hour < 6 or hour >= 22) else 0
            rows.append({
                'Id':    uid,
                'Time':  ts.strftime('%m/%d/%Y %I:%M:%S %p'),
                'Value': max(45, int(hr_base + diurnal + RNG.normal(0, 4))),
            })
    return rows


def main():
    profiles = ['healthy', 'declining', 'sedentary', 'recovery']
    hr_bases = {'healthy': 68, 'declining': 72, 'sedentary': 74, 'recovery': 76}

    activity_rows, sleep_rows, hr_rows = [], [], []

    for i in range(USERS):
        uid     = 1000000 + i
        profile = profiles[i % len(profiles)]
        ar = _generate_user(uid, profile)
        activity_rows.extend(ar)
        sleep_rows.extend(_generate_sleep(uid, ar))
        hr_rows.extend(_generate_hr(uid, hr_bases[profile]))

    pd.DataFrame(activity_rows).to_csv(OUT / 'dailyActivity_merged.csv',   index=False)
    pd.DataFrame(sleep_rows).to_csv(   OUT / 'sleepDay_merged.csv',         index=False)
    pd.DataFrame(hr_rows).to_csv(      OUT / 'heartrate_seconds_merged.csv',index=False)

    print(f'✅ Synthetic dataset saved to {OUT}')
    print(f'   Activity rows : {len(activity_rows)}')
    print(f'   Sleep rows    : {len(sleep_rows)}')
    print(f'   HR rows       : {len(hr_rows)}')


if __name__ == '__main__':
    main()
