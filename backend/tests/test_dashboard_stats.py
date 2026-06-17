import asyncio
import sys
from pathlib import Path

import httpx

backend_root = Path(__file__).parent.parent
sys.path.insert(0, str(backend_root.parent))

from backend.app.app import app
from backend.app.services.model_store import ModelStore


def test_dashboard_stats_endpoint():
    ModelStore.load()
    transport = httpx.ASGITransport(app=app)

    async def fetch_stats():
        async with httpx.AsyncClient(transport=transport, base_url='http://testserver') as client:
            return await client.get('/dashboard_stats')

    response = asyncio.run(fetch_stats())

    assert response.status_code == 200
    data = response.json()

    assert isinstance(data.get('total_users'), int)
    assert data['total_users'] > 0
    assert isinstance(data.get('clusters_found'), int)
    assert data['clusters_found'] > 0
    assert isinstance(data.get('best_silhouette'), float)
    assert 0.0 <= data['best_silhouette'] <= 1.0
    assert isinstance(data.get('anomalies'), int)
    assert data['anomalies'] >= 0
    assert isinstance(data.get('anomaly_rate'), float)
    assert 0.0 <= data['anomaly_rate'] <= 1.0
