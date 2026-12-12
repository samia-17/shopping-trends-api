# 🛍️ Shopping Trends API

A **FastAPI** service over a 3,900-customer shopping dataset: segment analytics, data-quality checks and an honest subscription model, plus a small dashboard and automatic Swagger docs.

## The interesting finding
The dataset is synthetic, and the API proves it with a built-in check (`GET /api/quality`):
- Every **woman** has *Subscription = No*, *Discount = No* and *Promo = No*
- **Discount Applied** and **Promo Code Used** are identical in all 3,900 rows
- **Everyone who subscribed is male and received a discount** (62.8% of men with a discount subscribe, nobody else does)

So predicting subscription needs only two fields. Cross-validated (5×5):

| Model | Inputs | ROC-AUC | F1 |
|---|---|---|---|
| Logistic Regression, all 16 features | 16 | 0.89 | 0.71 |
| Random Forest, all 16 features | 16 | 0.90 | 0.77 |
| **Logistic Regression, gender + discount** | **2** | **0.89** | **0.77** |

## Endpoints
| Method | Path | What it does |
|---|---|---|
| GET | `/` | Dashboard (calls the API below) |
| GET | `/docs` · `/redoc` | Interactive documentation |
| GET | `/api/summary` | Customers, revenue, average purchase and rating, subscription rate |
| GET | `/api/segments?by=category&metric=revenue&top=10` | Group by category, item, season, location, gender, age group, payment, shipping, frequency, size or color |
| GET | `/api/customers?gender=Male&category=Clothing&min_amount=50&limit=20` | Filter and page through customers |
| GET | `/api/quality` | Data-quality checks (missing, duplicates, the artifacts above) |
| GET | `/api/model` | Cross-validated model comparison |
| POST | `/api/predict/subscription` | `{"gender": "Male", "discount_applied": true}` → probability, explanation, caveat |

Invalid input returns a clear `422`; so does asking for a group with no customers (e.g. a woman with a discount) instead of inventing a number.

## Run it
```bash
pip install -r requirements.txt
uvicorn main:app --reload
# open http://127.0.0.1:8000  (dashboard)  and  http://127.0.0.1:8000/docs
```

## Test it
```bash
pip install -r requirements-dev.txt
pytest
```

## Retrain / recompute the comparison
```bash
python train.py
```

## Deploy free on Render
1. Push this folder to a public GitHub repo
2. [render.com](https://render.com) → **New** → **Blueprint** (it reads `render.yaml`) or **Web Service**
   - Build: `pip install -r requirements.txt`
   - Start: `uvicorn main:app --host 0.0.0.0 --port $PORT`
3. Copy the `https://….onrender.com` link into your portfolio. (Free instances sleep when idle, so the first load can take ~30 s.)

A `Dockerfile` is included if you prefer containers.

## Structure
```
├── main.py              # FastAPI app
├── static/index.html    # dashboard (plain HTML + JS, no build step)
├── train.py             # cross-validated model comparison
├── tests/test_api.py    # 6 tests
├── model/metrics.json   # results used by the API
├── data/shopping_trends.csv
├── requirements.txt · requirements-dev.txt · render.yaml · Dockerfile
```

Built by **Samia Hassan** — Machine Learning Trainee @ NTI
