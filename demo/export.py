"""Export aggregates from the processed Olist files for the browser demo.

Run the notebook first, then: python demo/export.py path/to/data/processed
"""
import json
import sys
import warnings
from pathlib import Path

import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
HERE, P = Path(__file__).parent, Path(sys.argv[1])
weekly = pd.read_csv(P / "weekly_demand.csv", parse_dates=["week_start"], index_col="week_start").orders
spec = dict(order=(0, 1, 2), seasonal_order=(1, 1, 1, 26), enforce_stationarity=False, enforce_invertibility=False)
held = SARIMAX(weekly.iloc[:-8], **spec).fit(disp=False).forecast(8)
ahead = SARIMAX(weekly, **spec).fit(disp=False).get_forecast(20)
band = ahead.conf_int(alpha=0.2)
m = pd.read_csv(P / "master_df.csv", usecols=["order_id", "category", "revenue", "year_month", "late_delivery", "delivery_days"])
sellers = pd.read_csv(P / "seller_risk_scores.csv")
# Other models' held-out forecasts, copied from the notebook output.
xgb = [1495.81, 1490.59, 1479.03, 1512.97, 1342.79, 1355.54, 973.37, 1139.31]
hw = [772.25, 827.95, 966.65, 1145.35, 1268.06, 1372.76, 1258.46, 1258.16]
data = {
    "weeks": [str(d.date()) for d in weekly.index], "orders": weekly.astype(int).tolist(),
    "std": float(weekly.std()), "mean": float(weekly.mean()),
    "held": {"SARIMA": [round(v, 2) for v in held], "Naive": [1398] * 8, "XGBoost": xgb, "Holt-Winters": hw},
    "ahead": {"weeks": [str(d.date()) for d in ahead.predicted_mean.index], "mean": ahead.predicted_mean.round(1).tolist(),
              "low": band.iloc[:, 0].round(1).tolist(), "high": band.iloc[:, 1].round(1).tolist()},
    "categories": [[k, round(v)] for k, v in m.groupby("category").revenue.sum().nlargest(10).items()],
    "sellers": [[r.seller_id[:8], int(r.total_orders), round(r.late_rate, 4), round(r.avg_days_late, 1),
                 round(r.avg_actual_days, 1), round(r.risk_score, 1)] for r in sellers.itertuples()],
}
(HERE / "data.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
print(data["held"]["SARIMA"], data["ahead"]["mean"][:4], data["ahead"]["low"][:4], len(sellers))
