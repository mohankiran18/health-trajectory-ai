import time
import requests
import os

API_URL = "http://127.0.0.1:8000"

def test_health():
    print("Testing /health...")
    r = requests.get(f"{API_URL}/health", headers={"X-User-Id": "test_user_script"})
    assert r.status_code == 200, f"Expected 200, got {r.status_code}"
    print("[OK] /health")
    
def test_upload():
    print("Testing /upload_data...")
    # write a simple csv for testing
    csv_content = "user_id,date,TotalSteps,Calories\nuser1,2023-01-01,10000,2000"
    with open("temp_test.csv", "w") as f:
        f.write(csv_content)
    
    with open("temp_test.csv", "rb") as f:
        files = {"file": ("temp_test.csv", f, "text/csv")}
        r = requests.post(f"{API_URL}/upload_data", files=files, headers={"X-User-Id": "test_user_script"})
        
    assert r.status_code == 200, f"Expected 200, got {r.status_code} - {r.text}"
    print("[OK] /upload_data")
    if os.path.exists("temp_test.csv"):
        os.remove("temp_test.csv")
    return r.json()

if __name__ == "__main__":
    try:
        test_health()
        res = test_upload()
        print("Test Suite Passed successfully!")
    except Exception as e:
        print(f"Test Failed: {e}")
