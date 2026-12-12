"""Shopping Trends API — FastAPI service over the 3,900-customer shopping dataset.

Run:  uvicorn main:app --reload      then open http://127.0.0.1:8000  (dashboard)  or  /docs  (Swagger)
"""
import json
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).parent

# ------------------------------------------------------------------ data (loaded once at start-up)
df = pd.read_csv(ROOT / "data" / "shopping_trends.csv")
df["Age group"] = pd.cut(df["Age"], bins=[0, 25, 40, 60, np.inf], labels=["Young", "Adult", "Middle", "Senior"], right=False).astype(str)
df["subscribed"] = (df["Subscription Status"] == "Yes").astype(int)
MODEL = json.loads((ROOT / "model" / "metrics.json").read_text())

SEGMENT_FIELDS = {"category": "Category", "item": "Item Purchased", "season": "Season", "location": "Location",
                  "gender": "Gender", "age_group": "Age group", "payment_method": "Payment Method",
                  "shipping_type": "Shipping Type", "frequency": "Frequency of Purchases", "size": "Size", "color": "Color"}
SegmentBy = Literal[tuple(SEGMENT_FIELDS)]            # type: ignore[valid-type]
Metric = Literal["customers", "revenue", "avg_purchase", "avg_rating", "subscription_rate"]

tags = [{"name": "Explore", "description": "Summaries and segments of the shopping data"},
        {"name": "Data quality", "description": "Checks that explain how far the data can be trusted"},
        {"name": "Subscription model", "description": "What predicts a subscription, and how well"}]
app = FastAPI(
    title="Shopping Trends API",
    summary="Segments, data-quality checks and an honest subscription model for 3,900 customers.",
    description="Built by **Samia Hassan**. The dataset is synthetic: see `/api/quality` for what that means for any model.",
    version="1.0.0", openapi_tags=tags)


# ------------------------------------------------------------------ schemas
class Summary(BaseModel):
    customers: int
    total_revenue: float
    avg_purchase: float
    avg_rating: float
    subscription_rate: float
    top_category: str
    columns: int


class SegmentRow(BaseModel):
    segment: str
    value: float
    customers: int


class SegmentResponse(BaseModel):
    by: str
    metric: str
    rows: list[SegmentRow]


class QualityCheck(BaseModel):
    name: str
    status: Literal["ok", "warning"]
    message: str
    details: dict = {}


class CustomerRow(BaseModel):
    customer_id: int
    age: int
    gender: str
    item: str
    category: str
    amount: int
    season: str
    subscribed: bool


class CustomerPage(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[CustomerRow]


class SubscriptionRequest(BaseModel):
    gender: Literal["Female", "Male"] = Field(description="Customer gender as recorded in the dataset")
    discount_applied: bool = Field(description="Whether a discount (or promo code, identical in this data) was applied")

    model_config = {"json_schema_extra": {"examples": [{"gender": "Male", "discount_applied": True}]}}


class SubscriptionResponse(BaseModel):
    probability: float
    prediction: Literal["Yes", "No"]
    customers_in_group: int
    subscribed_in_group: int
    explanation: str
    caveat: str


# ------------------------------------------------------------------ helpers
def metric_frame(by_col: str, metric: str) -> pd.DataFrame:
    g = df.groupby(by_col)
    out = pd.DataFrame({"customers": g.size()})
    out["revenue"] = g["Purchase Amount (USD)"].sum()
    out["avg_purchase"] = g["Purchase Amount (USD)"].mean()
    out["avg_rating"] = g["Review Rating"].mean()
    out["subscription_rate"] = g["subscribed"].mean()
    return out


# ------------------------------------------------------------------ endpoints
@app.get("/api/health", tags=["Explore"])
def health() -> dict:
    return {"status": "ok", "rows": len(df)}


@app.get("/api/summary", response_model=Summary, tags=["Explore"])
def summary():
    return Summary(customers=len(df), total_revenue=float(df["Purchase Amount (USD)"].sum()),
                   avg_purchase=round(float(df["Purchase Amount (USD)"].mean()), 2),
                   avg_rating=round(float(df["Review Rating"].mean()), 2),
                   subscription_rate=round(float(df["subscribed"].mean()), 4),
                   top_category=str(df["Category"].value_counts().idxmax()), columns=int(df.shape[1] - 2))


@app.get("/api/segments", response_model=SegmentResponse, tags=["Explore"])
def segments(by: SegmentBy = Query("category", description="Group customers by this field"),
             metric: Metric = Query("revenue", description="What to compute for each group"),
             top: int = Query(10, ge=1, le=60, description="Return only the top N groups")):
    col = SEGMENT_FIELDS[by]
    frame = metric_frame(col, metric).sort_values(metric, ascending=False).head(top)
    rows = [SegmentRow(segment=str(i), value=round(float(r[metric]), 4), customers=int(r["customers"])) for i, r in frame.iterrows()]
    return SegmentResponse(by=by, metric=metric, rows=rows)


@app.get("/api/customers", response_model=CustomerPage, tags=["Explore"])
def customers(gender: Literal["Female", "Male"] | None = None, category: str | None = None, season: str | None = None,
              subscribed: bool | None = None, min_amount: int | None = Query(None, ge=0), max_amount: int | None = Query(None, ge=0),
              limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
    q = df
    if gender:
        q = q[q["Gender"] == gender]
    if category:
        q = q[q["Category"].str.lower() == category.lower()]
    if season:
        q = q[q["Season"].str.lower() == season.lower()]
    if subscribed is not None:
        q = q[q["subscribed"] == int(subscribed)]
    if min_amount is not None:
        q = q[q["Purchase Amount (USD)"] >= min_amount]
    if max_amount is not None:
        q = q[q["Purchase Amount (USD)"] <= max_amount]
    page = q.iloc[offset: offset + limit]
    items = [CustomerRow(customer_id=int(r["Customer ID"]), age=int(r["Age"]), gender=r["Gender"], item=r["Item Purchased"],
                         category=r["Category"], amount=int(r["Purchase Amount (USD)"]), season=r["Season"],
                         subscribed=bool(r["subscribed"])) for _, r in page.iterrows()]
    return CustomerPage(total=len(q), limit=limit, offset=offset, items=items)


@app.get("/api/quality", response_model=list[QualityCheck], tags=["Data quality"])
def quality():
    yes = lambda c: (df[c] == "Yes")
    by_gender = {g: {c: round(float(yes(c)[df["Gender"] == g].mean()), 3) for c in ["Subscription Status", "Discount Applied", "Promo Code Used"]}
                 for g in ["Female", "Male"]}
    female_zero = all(v == 0 for v in by_gender["Female"].values())
    same = bool((df["Discount Applied"] == df["Promo Code Used"]).all())
    sub_only = bool(df.loc[df["subscribed"] == 1, "Discount Applied"].eq("Yes").all() and df.loc[df["subscribed"] == 1, "Gender"].eq("Male").all())
    return [
        QualityCheck(name="Missing values", status="ok" if int(df.isna().sum().sum()) == 0 else "warning",
                     message=f"{int(df.isna().sum().sum())} missing cells.", details={}),
        QualityCheck(name="Duplicate customers", status="ok" if not df["Customer ID"].duplicated().any() else "warning",
                     message=f"{int(df['Customer ID'].duplicated().sum())} duplicate customer IDs."),
        QualityCheck(name="Women never subscribe or use discounts", status="warning" if female_zero else "ok",
                     message="Every woman has Subscription = No, Discount = No and Promo = No. Real customers don't behave like this, "
                             "so the data is almost certainly synthetic.", details=by_gender),
        QualityCheck(name="Discount and promo code are the same column", status="warning" if same else "ok",
                     message="Discount Applied equals Promo Code Used in every row, so they carry one piece of information, not two."),
        QualityCheck(name="Subscription is fully explained by two fields", status="warning" if sub_only else "ok",
                     message="Everyone who subscribed is male and received a discount. Nothing else (age, item, price, location…) is needed to predict it."),
    ]


@app.get("/api/model", tags=["Subscription model"])
def model_info():
    """Cross-validated comparison (5 folds x 5 repeats) of models that predict `Subscription Status`."""
    return {"cv": MODEL["cv"], "rates": MODEL["rates"],
            "takeaway": "Gender and discount alone match models using all 16 features, so the 'model' is really a two-field lookup."}


@app.post("/api/predict/subscription", response_model=SubscriptionResponse, tags=["Subscription model"])
def predict_subscription(req: SubscriptionRequest):
    row = next((r for r in MODEL["rates"] if r["gender"] == req.gender and r["discount_applied"] == req.discount_applied), None)
    if row is None:   # no customers in that group (e.g. female with a discount)
        group = df[(df["Gender"] == req.gender)]
        raise HTTPException(status_code=422, detail=f"The dataset has no {req.gender.lower()} customers with discount_applied={req.discount_applied}"
                                                      f" ({len(group)} {req.gender.lower()} customers, none with a discount), so no estimate is possible.")
    p = row["rate"]
    return SubscriptionResponse(
        probability=p, prediction="Yes" if p >= 0.5 else "No", customers_in_group=row["customers"], subscribed_in_group=row["subscribed"],
        explanation=f"{row['subscribed']} of {row['customers']} {req.gender.lower()} customers "
                    f"{'with' if req.discount_applied else 'without'} a discount subscribed.",
        caveat="Learned from a synthetic dataset where subscription depends only on gender and discount; do not expect this on real customers.")


app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")


@app.get("/", include_in_schema=False)
def dashboard():
    return FileResponse(ROOT / "static" / "index.html")
