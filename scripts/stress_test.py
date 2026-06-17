import asyncio
import time
import json
import statistics
import aiohttp
import os
import pandas as pd
import numpy as np

API_URL = "http://127.0.0.1:8000/api"

# Generate a noisy/adversarial dataset
def generate_noisy_window(num_samples=7):
    window = []
    for _ in range(num_samples):
        window.append({
            "user_id": "stress_test_user",
            "date": "2024-05-01",
            "TotalSteps": int(np.random.normal(5000, 5000)), # Noisy
            "Calories": float(np.random.uniform(-100, 5000)),
            "VeryActiveMinutes": int(np.random.randint(0, 1440)),
            "SedentaryMinutes": int(np.random.randint(0, 1440)),
            "TotalMinutesAsleep": int(np.random.randint(0, 1440)),
            "hr_mean": float(np.random.normal(80, 40)),
            "hr_std": float(np.random.uniform(0, 50))
        })
    return window

async def measure_request(session, url, payload, headers):
    start = time.time()
    status = 0
    try:
        async with session.post(url, json=payload, headers=headers) as resp:
            status = resp.status
            await resp.json()
    except Exception as e:
        status = 500
    latency = time.time() - start
    return latency, status

async def stress_test_endpoint(name, url, payload_gen, concurrency=10, total_requests=50):
    print(f"--- Stress Testing: {name} ---")
    headers = {"X-User-Id": "stress_tester"}
    
    latencies = []
    statuses = []
    
    start_time = time.time()
    
    async with aiohttp.ClientSession() as session:
        tasks = []
        for _ in range(total_requests):
            tasks.append(measure_request(session, url, payload_gen(), headers))
            
            if len(tasks) >= concurrency:
                results = await asyncio.gather(*tasks)
                for l, s in results:
                    latencies.append(l)
                    statuses.append(s)
                tasks = []
                
        if tasks:
            results = await asyncio.gather(*tasks)
            for l, s in results:
                latencies.append(l)
                statuses.append(s)

    total_time = time.time() - start_time
    
    successes = sum(1 for s in statuses if s == 200)
    
    print(f"Total Requests: {total_requests}")
    print(f"Concurrency: {concurrency}")
    print(f"Success Rate: {successes}/{total_requests} ({(successes/total_requests)*100:.1f}%)")
    print(f"Throughput: {total_requests/total_time:.2f} req/s")
    if latencies:
        print(f"Latency p50: {statistics.median(latencies):.4f}s")
        print(f"Latency p95: {np.percentile(latencies, 95):.4f}s")
        print(f"Latency p99: {np.percentile(latencies, 99):.4f}s")
    print("")

async def main():
    print("Starting Stress Test...")
    
    # 1. Inference / analyze_trajectory
    await stress_test_endpoint(
        "Analyze Trajectory (Inference)",
        f"{API_URL}/analyze_trajectory",
        lambda: {"window": generate_noisy_window()},
        concurrency=10,
        total_requests=100
    )
    
    # 2. Gemini Cluster Explain
    await stress_test_endpoint(
        "Gemini Cluster Explain",
        f"{API_URL}/cluster/explain",
        lambda: {"cluster_id": 1, "cluster_stats": {"avg_steps": np.random.randint(2000,10000), "avg_sleep": 400}},
        concurrency=5,
        total_requests=20
    )
    
    # 3. Gemini Anomaly Explain
    await stress_test_endpoint(
        "Gemini Anomaly Explain",
        f"{API_URL}/anomaly/explain",
        lambda: {"anomaly_score": 0.8, "risk_level": "HIGH", "features": {"Steps": np.random.randint(1000, 20000)}},
        concurrency=5,
        total_requests=20
    )

if __name__ == "__main__":
    asyncio.run(main())
