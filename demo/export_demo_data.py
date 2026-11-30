"""
Export forecasts from the final model for the browser demo (docs/index.html).

Re-trains exactly the final configuration from the notebook (tuned HistGradientBoosting,
20 features, trained on target dates <= 2024-12-31) and writes docs/data.js with:
  * every test-period (2025-01-01 -> 2026-10-25) forecast for the 51 modelled cities,
  * a next-day forecast issued from each city's latest bulletin,
  * category probabilities from the class-balanced GBM classifier.

Run from the repository root:   python demo/export_demo_data.py
"""
import json, os
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.metrics import mean_absolute_error, r2_score, accuracy_score

SEED = 42
CATS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
BINS = [-1, 50, 100, 200, 300, 400, 500]
BEST = dict(learning_rate=0.05, max_leaf_nodes=15, max_iter=600)   # chosen on 2024 validation (see notebook 4.2)

def to_cat(aqi):
    return pd.cut(np.clip(np.asarray(aqi, dtype=float), 0, 500), BINS, labels=CATS).astype(str)

# ---- load + clean (same steps as notebook section 1) ----
df = pd.read_csv("data/cpcb_aqi_bulletins.csv")
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["city"] = df["city"].str.strip()
df = df.dropna(subset=["date"]).drop_duplicates(["city", "date"])
df = df[(df.aqi >= 0) & (df.aqi <= 500)].copy()
df["no_stations"] = df["no_stations"].replace(0, np.nan)
df["prominent_pollutant"] = df["prominent_pollutant"].fillna("Unknown")
for p in ["PM2.5", "PM10", "O3", "CO", "NO2", "SO2"]:
    df["pp_" + p.replace(".", "")] = df["prominent_pollutant"].str.contains(p, regex=False).astype(int)
df = df.sort_values(["city", "date"]).reset_index(drop=True)

counts = df.city.value_counts()
MODEL_CITIES = sorted(counts[counts >= 3000].index)
nat = df.groupby("date").aqi.mean().rename("nat_mean").asfreq("D").interpolate(limit=3)

def build_features(d, horizon=1):
    frames = []
    for c, g in d[d.city.isin(MODEL_CITIES)].groupby("city"):
        g = g.set_index("date").asfreq("D")
        a = g["aqi"]
        f = pd.DataFrame(index=g.index)
        f["city"] = c
        f["lag1"] = a; f["lag2"] = a.shift(1); f["lag3"] = a.shift(2); f["lag7"] = a.shift(6)
        f["roll7_mean"] = a.rolling(7, min_periods=4).mean()
        f["roll30_mean"] = a.rolling(30, min_periods=15).mean()
        f["roll7_std"] = a.rolling(7, min_periods=4).std()
        f["diff1"] = a - a.shift(1)
        for p in ["pp_PM25", "pp_PM10", "pp_O3", "pp_CO"]:
            f[p] = g[p]
        f["stations"] = g["no_stations"]
        f["nat_mean"] = nat.reindex(g.index).values
        f["nat_diff1"] = f["nat_mean"] - nat.reindex(g.index - pd.Timedelta(days=1)).values
        td = g.index + pd.Timedelta(days=horizon)
        f["target_date"] = td
        doy = td.day_of_year
        f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25); f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        f["month"] = td.month; f["weekday"] = td.day_of_week
        f["y"] = a.shift(-horizon)
        frames.append(f)
    out = pd.concat(frames).reset_index().rename(columns={"index": "date"})
    return out.dropna(subset=["lag1"])          # keep rows with unknown y: they are the next-day forecasts

ALL = ["lag1", "lag2", "lag3", "lag7", "roll7_mean", "roll30_mean", "roll7_std", "diff1",
       "doy_sin", "doy_cos", "month", "weekday", "city",
       "pp_PM25", "pp_PM10", "pp_O3", "pp_CO", "stations", "nat_mean", "nat_diff1"]

def prep_X(d):
    X = d[ALL].copy()
    X["city"] = pd.Categorical(X["city"], categories=MODEL_CITIES)
    return X

feat = build_features(df)
labelled = feat.dropna(subset=["y"])
trval = labelled[labelled.target_date <= "2024-12-31"]
test = labelled[labelled.target_date >= "2025-01-01"].copy()

cat_mask = [f == "city" for f in ALL]
common = dict(min_samples_leaf=40, l2_regularization=1.0, early_stopping=False, random_state=SEED,
              categorical_features=cat_mask, **BEST)
reg = HistGradientBoostingRegressor(**common).fit(prep_X(trval), trval.y)
clf = HistGradientBoostingClassifier(class_weight="balanced", **common).fit(prep_X(trval), to_cat(trval.y))

test["pred"] = np.clip(reg.predict(prep_X(test)), 0, 500)
mae = mean_absolute_error(test.y, test.pred)
mae_p = mean_absolute_error(test.y, test.lag1)
print(f"Test MAE  GBM {mae:.3f}  persistence {mae_p:.3f}  (notebook: 17.949 / 19.484)")

# ---- next-day forecast from each city's latest bulletin ----
latest = feat.sort_values("date").groupby("city").tail(1)
latest_pred = np.clip(reg.predict(prep_X(latest)), 0, 500)
proba = clf.predict_proba(prep_X(latest))
cls_order = list(clf.classes_)

base = pd.Timestamp("2025-01-01")
cities = {}
for i, (_, r) in enumerate(latest.iterrows()):
    c = r.city
    t = test[test.city == c].sort_values("target_date")
    cities[c] = {
        "d": ((t.target_date - base).dt.days).astype(int).tolist(),
        "y": t.y.round().astype(int).tolist(),
        "p": t.pred.round().astype(int).tolist(),
        "per": t.lag1.round().astype(int).tolist(),
        "mae": round(float((t.y - t.pred).abs().mean()), 2),
        "mae_per": round(float((t.y - t.lag1).abs().mean()), 2),
        "cat_acc": round(float(accuracy_score(to_cat(t.y), to_cat(t.pred))), 3),
        "next": {
            "issued": r.date.strftime("%Y-%m-%d"),
            "for": r.target_date.strftime("%Y-%m-%d"),
            "today": int(round(r.lag1)),
            "pred": int(round(latest_pred[i])),
            "proba": {k: round(float(proba[i][cls_order.index(k)]), 3) if k in cls_order else 0.0 for k in CATS},
        },
    }

out = {
    "base": "2025-01-01",
    "overall": {"mae": round(mae, 2), "mae_per": round(mae_p, 2),
                "r2": round(float(r2_score(test.y, test.pred)), 3),
                "r2_per": round(float(r2_score(test.y, test.lag1)), 3),
                "cat_acc": round(float(accuracy_score(to_cat(test.y), to_cat(test.pred))), 3),
                "n": int(len(test)), "cities": len(MODEL_CITIES)},
    "cities": cities,
}
os.makedirs("docs", exist_ok=True)
with open("docs/data.js", "w", encoding="utf-8") as f:
    f.write("window.AQI_DATA = " + json.dumps(out, separators=(",", ":")) + ";\n")
print("Wrote docs/data.js", os.path.getsize("docs/data.js") // 1024, "KB")
