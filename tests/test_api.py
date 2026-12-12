import sys
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from main import app  # noqa: E402

client = TestClient(app)


def test_health_and_summary():
    assert client.get("/api/health").json()["status"] == "ok"
    s = client.get("/api/summary").json()
    assert s["customers"] == 3900 and 0.26 < s["subscription_rate"] < 0.28


def test_segments_sorted_and_validated():
    r = client.get("/api/segments", params={"by": "category", "metric": "revenue", "top": 3}).json()
    vals = [x["value"] for x in r["rows"]]
    assert len(vals) == 3 and vals == sorted(vals, reverse=True)
    assert client.get("/api/segments", params={"by": "nonsense"}).status_code == 422
    assert client.get("/api/segments", params={"metric": "profit"}).status_code == 422


def test_customers_filters_and_paging():
    r = client.get("/api/customers", params={"gender": "Female", "subscribed": True}).json()
    assert r["total"] == 0                                  # the data artifact
    r = client.get("/api/customers", params={"category": "clothing", "min_amount": 90, "limit": 5}).json()
    assert len(r["items"]) <= 5 and all(i["amount"] >= 90 and i["category"] == "Clothing" for i in r["items"])
    assert client.get("/api/customers", params={"limit": 1000}).status_code == 422


def test_quality_flags_the_artifacts():
    checks = {c["name"]: c for c in client.get("/api/quality").json()}
    assert checks["Women never subscribe or use discounts"]["status"] == "warning"
    assert checks["Discount and promo code are the same column"]["status"] == "warning"
    assert checks["Missing values"]["status"] == "ok"


def test_prediction_groups():
    p = client.post("/api/predict/subscription", json={"gender": "Male", "discount_applied": True}).json()
    assert p["prediction"] == "Yes" and 0.6 < p["probability"] < 0.65
    p = client.post("/api/predict/subscription", json={"gender": "Female", "discount_applied": False}).json()
    assert p["prediction"] == "No" and p["probability"] == 0.0
    assert client.post("/api/predict/subscription", json={"gender": "Female", "discount_applied": True}).status_code == 422
    assert client.post("/api/predict/subscription", json={"gender": "X", "discount_applied": True}).status_code == 422


def test_model_and_dashboard():
    cv = client.get("/api/model").json()["cv"]
    two = next(m for m in cv if "gender + discount" in m["model"])
    full = next(m for m in cv if m["model"].startswith("Logistic Regression, all"))
    assert two["roc_auc"] >= full["roc_auc"] - 0.01
    assert client.get("/").status_code == 200
