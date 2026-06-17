"""E2E validation of the updated backend API with new clustering response."""
import requests
import json

BASE = "http://127.0.0.1:8000"

def test_health():
    r = requests.get(f"{BASE}/health", timeout=5)
    assert r.status_code == 200, f"Health check failed: {r.status_code}"
    print("[PASS] /health ->", r.json().get("status", "ok"))

def test_clusters():
    r = requests.get(f"{BASE}/get_clusters", timeout=5)
    assert r.status_code == 200, f"Clusters failed: {r.status_code}"
    data = r.json()
    print(f"[PASS] /get_clusters -> {len(data)} profiles")

def test_scatter():
    r = requests.get(f"{BASE}/get_scatter?method=pca", timeout=5)
    assert r.status_code == 200, f"Scatter failed: {r.status_code}"
    data = r.json()
    print(f"[PASS] /get_scatter -> {len(data.get('x', []))} points")

def test_analyze():
    # Build a 7-day window from realistic data
    window = []
    for i in range(7):
        window.append({
            "user_id": "test_user",
            "date": f"2024-03-{15+i}",
            "TotalSteps": 7500 + i * 100,
            "Calories": 2200 + i * 20,
            "VeryActiveMinutes": 30 + i,
            "SedentaryMinutes": 700 - i * 10,
            "TotalMinutesAsleep": 420 + i * 5,
            "hr_mean": 72 + i * 0.5,
            "hr_std": 8.0
        })
    
    payload = {"window": window}
    r = requests.post(f"{BASE}/analyze_trajectory", json=payload, timeout=10)
    assert r.status_code == 200, f"Analyze failed: {r.status_code} - {r.text}"
    data = r.json()
    
    print(f"[PASS] /analyze_trajectory:")
    print(f"  is_anomaly: {data.get('is_anomaly')}")
    print(f"  anomaly_score: {data.get('anomaly_score')}")
    print(f"  cluster_id: {data.get('cluster_id')}")
    print(f"  risk_level: {data.get('risk_level')}")
    print(f"  silhouette: {data.get('silhouette')}")
    print(f"  model: {data.get('model')}")
    print(f"  k: {data.get('k')}")
    print(f"  pca_components: {data.get('pca_components')}")
    print(f"  features_used: {len(data.get('features_used', []))} features")
    
    clusters = data.get('clusters')
    if clusters:
        print(f"  clusters.labels: {len(clusters.get('labels', []))} entries")
        print(f"  clusters.centroids: {len(clusters.get('centroids', []))} entries")
        print(f"  clusters.cluster_summary: {len(clusters.get('cluster_summary', []))} entries")
        if clusters.get('cluster_summary'):
            print(f"    First summary: {clusters['cluster_summary'][0]}")
    else:
        print("  clusters: None (not loaded)")
    
    return data

if __name__ == "__main__":
    print("=" * 50)
    print("E2E Backend API Validation")
    print("=" * 50)
    
    try:
        test_health()
        test_clusters()
        test_scatter()
        result = test_analyze()
        
        print("\n" + "=" * 50)
        print("ALL TESTS PASSED!")
        print("=" * 50)
    except Exception as e:
        print(f"\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
