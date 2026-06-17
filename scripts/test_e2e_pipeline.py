import os
import requests
import time

API_URL = "http://127.0.0.1:8000/api"

def run_test(filename, file_path):
    print(f"--- Testing {filename} ---")
    
    # 1. Upload
    with open(file_path, 'rb') as f:
        files = {'file': (filename, f, 'text/csv')}
        resp = requests.post(f"{API_URL}/upload_data", files=files, headers={"X-User-Id": "test_user"})
    
    if resp.status_code != 200 and resp.status_code != 202:
        print(f"Upload failed: {resp.text}")
        return
        
    data = resp.json()
    job_id = data.get('job_id')
    dataset_id = data.get('dataset_id')
    
    print(f"Upload successful. Job ID: {job_id}, Dataset ID: {dataset_id}")
    
    if not job_id:
        print("Synchronous processing completed.")
    else:
        # 2. Poll Status
        for _ in range(30):
            status_resp = requests.get(f"{API_URL}/upload_status?job_id={job_id}")
            if status_resp.status_code == 200:
                status_data = status_resp.json()
                if status_data.get('status') == 'completed':
                    print("Processing completed!")
                    break
                elif status_data.get('status') == 'failed':
                    print(f"Processing failed: {status_data.get('error_message')}")
                    return
            time.sleep(1)
            
    # 3. Get Processed Dataset (Mock preview analysis)
    dataset_resp = requests.get(f"{API_URL}/get_uploaded_dataset?dataset_id={dataset_id}&limit=7")
    if dataset_resp.status_code != 200:
        print(f"Failed to fetch dataset: {dataset_resp.text}")
        return
        
    samples = dataset_resp.json().get('samples', [])
    if len(samples) < 7:
        print(f"Not enough samples to test trajectory window. Found {len(samples)}")
    else:
        window = samples[:7]
        # Cleanup types for API
        clean_window = []
        for s in window:
            clean_window.append({
                "user_id": str(s.get("Id", s.get("user_id", "test"))),
                "date": s.get("ActivityDate", s.get("date")),
                "TotalSteps": int(s.get("TotalSteps", 0)),
                "Calories": float(s.get("Calories", 0)),
                "VeryActiveMinutes": int(s.get("VeryActiveMinutes", 0)),
                "SedentaryMinutes": int(s.get("SedentaryMinutes", 0)),
                "TotalMinutesAsleep": int(s.get("TotalMinutesAsleep", 0)),
                "hr_mean": float(s.get("hr_mean", 0)),
                "hr_std": float(s.get("hr_std", 0))
            })
            
        print("Sending trajectory window for analysis...")
        traj_resp = requests.post(f"{API_URL}/analyze_trajectory", json={"window": clean_window})
        
        if traj_resp.status_code == 200:
            result = traj_resp.json()
            print(f"Analysis Success! Anomaly Score: {result.get('anomaly_score')}, Risk: {result.get('risk_level')}")
            
            # Test Gemini Explain Endpoints
            cluster_id = result.get('cluster_id')
            if cluster_id is not None:
                print("Testing cluster explanation...")
                expl_resp = requests.post(f"{API_URL}/cluster/explain", json={
                    "cluster_id": cluster_id,
                    "cluster_stats": {"avg_steps": 10000, "avg_sleep": 450} # Mock stats
                })
                print(f"Cluster Explain: {expl_resp.status_code}")
                
            print("Testing anomaly explanation...")
            anom_expl = requests.post(f"{API_URL}/anomaly/explain", json={
                "anomaly_score": result.get('anomaly_score', 0),
                "risk_level": result.get('risk_level', 'LOW'),
                "features": {"Steps": 5000, "Sleep": 300} # Mock
            })
            print(f"Anomaly Explain: {anom_expl.status_code}")
        else:
            print(f"Analysis failed: {traj_resp.text}")

def main():
    test_dir = "test_csv"
    files = ["ideal_user.csv", "irregular_user.csv", "sedentary_user.csv", "athlete_user.csv"]
    
    for f in files:
        path = os.path.join(test_dir, f)
        if os.path.exists(path):
            run_test(f, path)
            print("\n")
        else:
            print(f"File {path} not found.")

if __name__ == "__main__":
    main()
