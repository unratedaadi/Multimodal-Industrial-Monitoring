import os
os.environ['MIM_DATABASE_URL'] = 'sqlite://'
from fastapi.testclient import TestClient
from backend.app import app


def test_inspection_roundtrip():
    with TestClient(app) as client:
        assert client.get('/health').json()['status'] == 'ok'
        row = {'event_id':'a','product_id':'p','batch_id':'b','label':None}
        assert client.post('/inspections',json=row).status_code == 201
        assert client.get('/inspections').json()[0]['event_id'] == 'a'
        assert client.post('/inspections',json=row).status_code == 409
