# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Forecasting Next-Day Air Quality in Indian Cities
# ### A Decade of CPCB AQI Bulletins (May 2015 – Oct 2026)
# **Essentials of Data Science (CS5113) — Final Project**
#
# **Pipeline:** data acquisition → cleaning & validation → exploratory analysis → statistical tests →
# baselines → models → hyper-parameter tuning (validation set) → ablations → one final evaluation on an untouched test set → error analysis.
#
# **Data source:** daily AQI bulletins published by the Central Pollution Control Board (CPCB), parsed from the daily PDFs
# by UrbanEmissions.info (`github.com/urbanemissions-info/AQI_bulletins`, file `AllIndiaBulletinsMaster2026_openrefined.csv`).
# Each row = one city on one day: city-average AQI, AQI category, number of reporting stations, prominent pollutant.
#
# **Research questions**
# 1. **RQ1 (descriptive):** How does air quality vary across cities, seasons and years?
# 2. **RQ2 (inferential):** Did the 2020 COVID-19 lockdown significantly reduce AQI? Has AQI improved over time (post-NCAP, 2019)?
# 3. **RQ3 (predictive):** How accurately can we forecast tomorrow's AQI (and AQI category) from past bulletins, and which information matters most?

# %% [markdown]
# ## 0. Setup

# %%
import warnings, json, os, time
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, f1_score, recall_score, precision_score, confusion_matrix)
from sklearn.inspection import permutation_importance

SEED = 42
np.random.seed(SEED)
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Chart style (validated palette; single axis; thin marks; recessive grid)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
BLUES = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#666666", "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6, "axes.axisbelow": True,
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold", "lines.linewidth": 2,
})
RESULTS = {}

# CPCB National AQI breakpoints
CATS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor", "Severe"]
BINS = [-1, 50, 100, 200, 300, 400, 500]
def to_cat(aqi):
    return pd.cut(np.clip(aqi, 0, 500), BINS, labels=CATS).astype(str)

# %% [markdown]
# ## 1. Data loading, cleaning and validation

# %%
raw = pd.read_csv("data/cpcb_aqi_bulletins.csv")
print("Raw shape:", raw.shape)
raw.head()

# %%
df = raw.copy()
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["city"] = df["city"].str.strip()
n0 = len(df)
report = {"raw_rows": n0, "bad_dates": int(df["date"].isna().sum())}
df = df.dropna(subset=["date"])
report["duplicate_city_date"] = int(df.duplicated(["city", "date"]).sum())
df = df.drop_duplicates(["city", "date"])
report["aqi_out_of_range"] = int(((df.aqi < 0) | (df.aqi > 500)).sum())
df = df[(df.aqi >= 0) & (df.aqi <= 500)]

# Consistency check: does the printed category match the CPCB band for the printed AQI?
df["cat_from_aqi"] = to_cat(df["aqi"])
mismatch = df["cat_from_aqi"] != df["aqi_category"]
report["category_mismatch"] = int(mismatch.sum())
print(df.loc[mismatch, ["date", "city", "aqi", "aqi_category", "cat_from_aqi"]].head())
# Decision: trust the numeric AQI (it is the measured quantity) and recompute the category.
df["aqi_category"] = df["cat_from_aqi"]
df = df.drop(columns="cat_from_aqi")

# Stations: early bulletins (2015-16) printed no station count -> recorded as 0, i.e. unknown.
report["stations_unknown(0)"] = int((df.no_stations == 0).sum())
df["no_stations"] = df["no_stations"].replace(0, np.nan)

# Prominent pollutant: can be a comma-separated list ("PM10, PM2.5") -> multi-hot flags
df["prominent_pollutant"] = df["prominent_pollutant"].fillna("Unknown")
for p in ["PM2.5", "PM10", "O3", "CO", "NO2", "SO2"]:
    df["pp_" + p.replace(".", "")] = df["prominent_pollutant"].str.contains(p, regex=False).astype(int)
# Note: "PM10" substring check must not match "PM2.5" and vice versa — they don't overlap, OK.

df = df.sort_values(["city", "date"]).reset_index(drop=True)
report["clean_rows"] = len(df)
report["cities"] = int(df.city.nunique())
report["date_min"], report["date_max"] = str(df.date.min().date()), str(df.date.max().date())
RESULTS["cleaning"] = report
pd.Series(report)

# %%
print(df.aqi.describe().round(1))
df.aqi_category.value_counts().reindex(CATS)

# %% [markdown]
# ## 2. Exploratory data analysis (RQ1)

# %%
# 2.1 Coverage: the monitoring network grew enormously -> any national average is NOT comparable across years
cov = df.groupby(df.date.dt.year).agg(cities=("city", "nunique"), rows=("aqi", "size"))
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.bar(cov.index, cov.cities, color=SERIES[0], width=0.7)
for x, y in zip(cov.index, cov.cities):
    ax.text(x, y + 4, str(y), ha="center", fontsize=8, color="#191919")
ax.set_title("Cities appearing in CPCB bulletins, per year"); ax.set_ylabel("Number of cities")
ax.set_xticks(cov.index); ax.grid(axis="x", visible=False)
plt.savefig("figures/fig1_coverage.png"); plt.show()
RESULTS["coverage"] = cov.cities.to_dict()
cov

# %%
# 2.2 Distribution of daily AQI and of categories
fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
axes[0].hist(df.aqi, bins=100, color=SERIES[0])
for b in BINS[1:-1]:
    axes[0].axvline(b, color="#666666", lw=0.8, ls="--")
axes[0].set_title("Daily city AQI (all rows)"); axes[0].set_xlabel("AQI"); axes[0].set_ylabel("City-days")
share = df.aqi_category.value_counts(normalize=True).reindex(CATS) * 100
axes[1].barh(CATS[::-1], share[::-1], color=[BLUES[i] for i in [6, 5, 4, 3, 2, 1]])  # darker = worse
for i, v in enumerate(share[::-1]):
    axes[1].text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8)
axes[1].set_title("Share of city-days by AQI category"); axes[1].set_xlabel("% of city-days"); axes[1].grid(axis="y", visible=False)
plt.tight_layout(); plt.savefig("figures/fig2_distribution.png"); plt.show()
RESULTS["category_share_pct"] = share.round(2).to_dict()
print("Skewness:", round(stats.skew(df.aqi), 3))

# %%
# 2.3 Which cities are most polluted? Use a fixed recent window (2024-01-01 .. 2025-12-31) and require >= 600 days
recent = df[(df.date >= "2024-01-01") & (df.date <= "2025-12-31")]
city_stats = recent.groupby("city").agg(days=("aqi", "size"), median_aqi=("aqi", "median"),
                                         mean_aqi=("aqi", "mean"),
                                         poor_or_worse_pct=("aqi", lambda s: (s > 200).mean() * 100))
city_stats = city_stats[city_stats.days >= 600].sort_values("median_aqi", ascending=False)
top = city_stats.head(15)
fig, ax = plt.subplots(figsize=(7, 4.6))
ax.barh(top.index[::-1], top.median_aqi[::-1], color=SERIES[1])
for i, (c, r) in enumerate(top[::-1].iterrows()):
    ax.text(r.median_aqi + 2, i, f"{r.median_aqi:.0f}", va="center", fontsize=8)
ax.set_title("15 most polluted cities, median daily AQI (2024–2025)")
ax.set_xlabel("Median AQI"); ax.grid(axis="y", visible=False)
plt.savefig("figures/fig3_top_cities.png"); plt.show()
print("Cities ranked:", len(city_stats))
RESULTS["top15_2024_25"] = top.round(1).reset_index().to_dict(orient="records")
RESULTS["cleanest5_2024_25"] = city_stats.tail(5).round(1).reset_index().to_dict(orient="records")
for c in ["Hyderabad", "Delhi", "Bengaluru", "Mumbai", "Chennai", "Kolkata"]:
    if c in city_stats.index:
        r = city_stats.loc[c]; rank = list(city_stats.index).index(c) + 1
        print(f"{c:10s} median={r.median_aqi:.0f}  poor+={r.poor_or_worse_pct:.1f}%  rank {rank}/{len(city_stats)}")
RESULTS["metro_2024_25"] = {c: {"median": float(city_stats.loc[c, "median_aqi"]),
                                 "poor_or_worse_pct": round(float(city_stats.loc[c, "poor_or_worse_pct"]), 1),
                                 "rank": list(city_stats.index).index(c) + 1}
                             for c in ["Hyderabad", "Delhi", "Bengaluru", "Mumbai", "Chennai", "Kolkata"] if c in city_stats.index}
RESULTS["n_ranked_cities"] = len(city_stats)

# %%
# 2.4 Seasonality: city x month heatmap for 12 large cities
big = ["Delhi", "Kolkata", "Lucknow", "Patna", "Ahmedabad", "Mumbai", "Pune", "Jaipur",
       "Hyderabad", "Bengaluru", "Chennai", "Thiruvananthapuram"]
season = (df[df.city.isin(big)].assign(month=lambda d: d.date.dt.month)
          .groupby(["city", "month"]).aqi.mean().unstack().reindex(big))
from matplotlib.colors import LinearSegmentedColormap
cmap = LinearSegmentedColormap.from_list("blues", BLUES)
fig, ax = plt.subplots(figsize=(9, 4.6))
im = ax.imshow(season.values, cmap=cmap, aspect="auto")
ax.set_xticks(range(12)); ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"])
ax.set_yticks(range(len(big))); ax.set_yticklabels(big); ax.grid(False)
for i in range(season.shape[0]):
    for j in range(12):
        v = season.values[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                color="#ffffff" if v > 170 else "#191919")
plt.colorbar(im, ax=ax, label="Mean AQI")
ax.set_title("Seasonality: mean AQI by month (2015–2026)")
plt.savefig("figures/fig4_seasonality.png"); plt.show()
RESULTS["delhi_month_mean"] = season.loc["Delhi"].round(0).to_dict()
RESULTS["hyd_month_mean"] = season.loc["Hyderabad"].round(0).to_dict()

# %%
# 2.5 Long-term trend for a fixed panel of metros (yearly median AQI, full years 2016-2025 only)
metros = ["Delhi", "Kolkata", "Mumbai", "Hyderabad", "Bengaluru", "Chennai"]
yr = (df[df.city.isin(metros) & df.date.dt.year.between(2016, 2025)]
      .groupby([df.date.dt.year, "city"]).aqi.median().unstack())
fig, ax = plt.subplots(figsize=(8, 3.8))
for i, c in enumerate(metros):
    ax.plot(yr.index, yr[c], color=SERIES[i], marker="o", ms=4, label=c)
ax.axvline(2019, color="#666666", ls="--", lw=0.8); ax.text(2019.05, ax.get_ylim()[1]*0.95, "NCAP launched", fontsize=8, color="#666666")
ax.set_title("Yearly median AQI, six metros (2016–2025)"); ax.set_ylabel("Median AQI"); ax.set_xlim(2015.7, 2026.3)
ax.legend(ncol=6, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
plt.savefig("figures/fig5_metro_trend.png"); plt.show()
yr.round(0)

# %%
# 2.6 Prominent pollutant (which pollutant drives the AQI)
pp = df[["pp_PM25", "pp_PM10", "pp_O3", "pp_CO", "pp_NO2", "pp_SO2"]].mean().mul(100).sort_values()
RESULTS["prominent_pollutant_pct"] = pp.round(1).to_dict()
fig, ax = plt.subplots(figsize=(6, 2.8))
ax.barh([s.replace("pp_", "").replace("PM25", "PM2.5") for s in pp.index], pp.values, color=SERIES[0])
for i, v in enumerate(pp.values): ax.text(v + 0.5, i, f"{v:.1f}%", va="center", fontsize=8)
ax.set_title("How often each pollutant is 'prominent'"); ax.set_xlabel("% of city-days (multi-label)"); ax.grid(axis="y", visible=False)
plt.savefig("figures/fig6_pollutant.png"); plt.show()

# %%
# 2.7 Persistence: autocorrelation of daily AQI -> motivates lag features
def acf_city(c, maxlag=30):
    s = df[df.city == c].set_index("date").aqi.asfreq("D")
    return [s.autocorr(l) for l in range(1, maxlag + 1)]
fig, ax = plt.subplots(figsize=(7, 3.2))
for i, c in enumerate(["Delhi", "Hyderabad", "Chennai"]):
    a = acf_city(c); ax.plot(range(1, 31), a, color=SERIES[i], marker="o", ms=3, label=c)
    RESULTS.setdefault("acf_lag1", {})[c] = round(a[0], 3)
    RESULTS.setdefault("acf_lag7", {})[c] = round(a[6], 3)
ax.set_title("Autocorrelation of daily AQI"); ax.set_xlabel("Lag (days)"); ax.set_ylabel("Correlation"); ax.legend(frameon=False)
plt.savefig("figures/fig7_acf.png"); plt.show()
RESULTS["acf_lag1"], RESULTS["acf_lag7"]

# %% [markdown]
# ## 3. Statistical analysis (RQ2)
# ### 3.1 COVID-19 lockdown (25 Mar – 31 May 2020) vs the same calendar window in 2019
# Unit of analysis = city (paired: same city, two years). H0: median paired difference = 0.
# Test: Wilcoxon signed-rank (non-parametric; AQI is skewed, n is moderate). Also report paired t-test for comparison.
# To rule out "it's just seasonal", the identical calendar window is compared, and as a placebo we compare 2018 vs 2019.

# %%
def window_mean(year, start="03-25", end="05-31"):
    w = df[(df.date >= f"{year}-{start}") & (df.date <= f"{year}-{end}")]
    g = w.groupby("city").aqi.agg(["mean", "size"])
    return g[g["size"] >= 45]["mean"]   # require >= 45 of 68 days reported
m19, m20, m18 = window_mean(2019), window_mean(2020), window_mean(2018)
pair = pd.concat([m19.rename("y2019"), m20.rename("y2020")], axis=1).dropna()
pair["pct_chg"] = (pair.y2020 - pair.y2019) / pair.y2019 * 100
w = stats.wilcoxon(pair.y2020, pair.y2019)
t = stats.ttest_rel(pair.y2020, pair.y2019)
diff = pair.y2020 - pair.y2019
# bootstrap 95% CI for the median % change
boot = [np.median(np.random.choice(pair.pct_chg, len(pair))) for _ in range(5000)]
placebo = pd.concat([m18.rename("y2018"), m19.rename("y2019")], axis=1).dropna()
wp = stats.wilcoxon(placebo.y2019, placebo.y2018)
lock = {"n_cities": len(pair), "mean_2019": round(pair.y2019.mean(), 1), "mean_2020": round(pair.y2020.mean(), 1),
        "median_pct_change": round(pair.pct_chg.median(), 1),
        "boot_ci95_median_pct": [round(np.percentile(boot, 2.5), 1), round(np.percentile(boot, 97.5), 1)],
        "cities_improved": int((diff < 0).sum()),
        "wilcoxon_W": float(w.statistic), "wilcoxon_p": float(w.pvalue),
        "paired_t": round(float(t.statistic), 3), "paired_t_p": float(t.pvalue),
        "cohens_dz": round(float(diff.mean() / diff.std(ddof=1)), 3),
        "placebo_2018_vs_2019_n": len(placebo),
        "placebo_median_pct_change": round(float(((placebo.y2019 - placebo.y2018) / placebo.y2018 * 100).median()), 1),
        "placebo_wilcoxon_p": float(wp.pvalue)}
RESULTS["lockdown"] = lock
print(json.dumps(lock, indent=1))
fig, ax = plt.subplots(figsize=(7, 3.6))
ps = pair.sort_values("pct_chg")
ax.bar(range(len(ps)), ps.pct_chg, color=[SERIES[0] if v < 0 else SERIES[1] for v in ps.pct_chg], width=0.8)
ax.axhline(0, color="#191919", lw=0.8)
ax.set_xticks([]); ax.set_xlabel(f"{len(ps)} cities, sorted by % change (blue = improved, orange = worsened)")
for k in [0, 1, len(ps) - 1]:
    ax.text(k, ps.pct_chg.iloc[k] + (-3 if ps.pct_chg.iloc[k] < 0 else 1.5), ps.index[k], rotation=90, fontsize=7, ha="center", va="top" if ps.pct_chg.iloc[k] < 0 else "bottom")
ax.set_ylabel("% change in mean AQI"); ax.grid(axis="x", visible=False)
ax.set_title("Lockdown window 2020 vs same window 2019, by city")
plt.savefig("figures/fig8_lockdown.png"); plt.show()

# %% [markdown]
# ### 3.2 Long-term trend (2016–2025) — has air quality improved since NCAP (2019)?
# For every city with all 10 full years (≥ 300 days/year), fit a Theil–Sen slope of yearly median AQI vs year
# (robust to outlier years) and a Mann–Kendall-type test via Kendall's tau. Also compare pre-NCAP (2016–18) vs post (2022–25) medians with Wilcoxon.

# %%
yearly = df[df.date.dt.year.between(2016, 2025)].assign(year=lambda d: d.date.dt.year)
cnt = yearly.groupby(["city", "year"]).aqi.size().unstack()
full = cnt[(cnt >= 300).all(axis=1)].index
ymed = yearly[yearly.city.isin(full)].groupby(["city", "year"]).aqi.median().unstack()
rows = []
for c, s in ymed.iterrows():
    sl = stats.theilslopes(s.values, s.index.values)
    kt = stats.kendalltau(s.index.values, s.values)
    rows.append({"city": c, "slope_per_year": sl.slope, "tau": kt.statistic, "p": kt.pvalue})
trend = pd.DataFrame(rows).set_index("city").sort_values("slope_per_year")
pre = ymed[[2016, 2017, 2018]].median(axis=1); post = ymed[[2022, 2023, 2024, 2025]].median(axis=1)
wt = stats.wilcoxon(post, pre)
RESULTS["trend"] = {"n_cities": len(trend), "sig_decreasing": int(((trend.p < 0.05) & (trend.slope_per_year < 0)).sum()),
                    "sig_increasing": int(((trend.p < 0.05) & (trend.slope_per_year > 0)).sum()),
                    "median_slope": round(float(trend.slope_per_year.median()), 2),
                    "pre_median": round(float(pre.median()), 1), "post_median": round(float(post.median()), 1),
                    "pre_post_wilcoxon_p": float(wt.pvalue),
                    "per_city": trend.round(3).reset_index().to_dict(orient="records")}
print({k: v for k, v in RESULTS["trend"].items() if k != "per_city"})
trend.round(3)

# %% [markdown]
# ### 3.3 Seasonal effect — is winter AQI different from monsoon AQI?
# Seasons (IMD): Winter = Dec–Feb, Pre-monsoon = Mar–May, Monsoon = Jun–Sep, Post-monsoon = Oct–Nov.
# Kruskal–Wallis across seasons on the 12 large cities' city-day AQI, then effect size (epsilon²).

# %%
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Pre-monsoon", 4: "Pre-monsoon", 5: "Pre-monsoon",
          6: "Monsoon", 7: "Monsoon", 8: "Monsoon", 9: "Monsoon", 10: "Post-monsoon", 11: "Post-monsoon"}
sd = df[df.city.isin(big)].assign(season=lambda d: d.date.dt.month.map(SEASON))
groups = [g.aqi.values for _, g in sd.groupby("season")]
kw = stats.kruskal(*groups)
eps2 = (kw.statistic - len(groups) + 1) / (len(sd) - len(groups))
RESULTS["season"] = {"kruskal_H": round(float(kw.statistic), 1), "p": float(kw.pvalue), "epsilon_sq": round(float(eps2), 3),
                     "median_by_season": sd.groupby("season").aqi.median().to_dict()}
RESULTS["season"]

# %% [markdown]
# ## 4. Forecasting tomorrow's AQI (RQ3)
# **Task:** given everything known at the end of day *t*, predict AQI on day *t+1* for a city.
#
# **Scope:** the 51 cities with ≥ 3,000 bulletin days (long histories; ~ 80% of all modelled days come from these).
#
# **Split (time-based, no leakage):** Train = up to 31-Dec-2023 · Validation = 2024 (model selection & tuning) · Test = 1-Jan-2025 → 25-Oct-2026 (touched once).
#
# **Features (all computed from days ≤ t):**
# - *Lags*: AQI at t, t−1, t−2, t−6 (i.e. 1, 2, 3, 7 days before the target)
# - *Rolling*: 7-day and 30-day mean, 7-day std, 1-day change
# - *Calendar*: target day-of-year (sin/cos), month, weekday
# - *City identity*
# - *Prominent pollutant flags* on day t, number of stations
# - *National context (our addition)*: mean AQI over all reporting cities on day t and its 1-day change — captures country-wide weather systems (e.g. winter inversions, monsoon onset) that hit many cities together.

# %%
counts = df.city.value_counts()
MODEL_CITIES = sorted(counts[counts >= 3000].index)
print(len(MODEL_CITIES), "cities")

nat = df.groupby("date").aqi.mean().rename("nat_mean")   # national mean over ALL cities that day
nat = nat.asfreq("D").interpolate(limit=3)

def build_features(d, horizon=1):
    frames = []
    for c, g in d[d.city.isin(MODEL_CITIES)].groupby("city"):
        g = g.set_index("date").asfreq("D")         # explicit daily calendar -> gaps become NaN
        g["city"] = c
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
        target_date = g.index + pd.Timedelta(days=horizon)
        f["target_date"] = target_date
        doy = target_date.dayofyear
        f["doy_sin"] = np.sin(2 * np.pi * doy / 365.25); f["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
        f["month"] = target_date.month; f["weekday"] = target_date.weekday
        f["y"] = a.shift(-horizon)
        frames.append(f)
    out = pd.concat(frames).reset_index().rename(columns={"index": "date"})
    out = out.dropna(subset=["y", "lag1"])         # need today's value and tomorrow's truth
    return out

feat = build_features(df, horizon=1)
train = feat[feat.target_date <= "2023-12-31"]
val = feat[(feat.target_date >= "2024-01-01") & (feat.target_date <= "2024-12-31")]
test = feat[feat.target_date >= "2025-01-01"]
RESULTS["split"] = {"train": len(train), "val": len(val), "test": len(test), "cities": len(MODEL_CITIES)}
RESULTS["split"]

# %%
GROUPS = {
    "lags": ["lag1", "lag2", "lag3", "lag7"],
    "rolling": ["roll7_mean", "roll30_mean", "roll7_std", "diff1"],
    "calendar": ["doy_sin", "doy_cos", "month", "weekday"],
    "city": ["city"],
    "pollutant": ["pp_PM25", "pp_PM10", "pp_O3", "pp_CO", "stations"],
    "national": ["nat_mean", "nat_diff1"],
}
ALL = sum(GROUPS.values(), [])

def metrics(y, p):
    y, p = np.asarray(y), np.clip(np.asarray(p), 0, 500)
    yc, pc = to_cat(y), to_cat(p)
    return {"MAE": mean_absolute_error(y, p), "RMSE": mean_squared_error(y, p) ** 0.5, "R2": r2_score(y, p),
            "CatAcc": accuracy_score(yc, pc), "CatMacroF1": f1_score(yc, pc, average="macro", labels=CATS, zero_division=0),
            "Within1Cat": float(np.mean(np.abs(pd.Categorical(yc, CATS).codes - pd.Categorical(pc, CATS).codes) <= 1)),
            "PoorAlert_Recall": recall_score(y > 200, p > 200, zero_division=0),
            "PoorAlert_Precision": precision_score(y > 200, p > 200, zero_division=0)}

def hgb(features, **kw):
    cat_mask = [f == "city" for f in features]
    params = dict(max_iter=500, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
                  early_stopping=False, random_state=SEED)
    params.update(kw)
    return HistGradientBoostingRegressor(categorical_features=cat_mask, **params)

def prep_X(d, features):
    X = d[features].copy()
    if "city" in features:
        X["city"] = pd.Categorical(X["city"], categories=MODEL_CITIES)
    return X

# %% [markdown]
# ### 4.1 Baselines (slide 13: "start with a simple baseline")

# %%
rows = {}
rows["B0 Global mean"] = (np.full(len(val), train.y.mean()), np.full(len(test), train.y.mean()))
rows["B1 Persistence (tomorrow = today)"] = (val.lag1.values, test.lag1.values)
clim = train.groupby(["city", "month"]).y.mean()
def climo(d): return d.set_index(["city", "month"]).index.map(clim).values.astype(float)
rows["B2 Climatology (city x month mean)"] = (climo(val), climo(test))
base_val = {k: metrics(val.y, v[0]) for k, v in rows.items()}
pd.DataFrame(base_val).T.round(3)

# %% [markdown]
# ### 4.2 Models — selected and tuned on the 2024 validation set only

# %%
num = [f for f in ALL if f != "city"]
ridge = make_pipeline(
    ColumnTransformer([("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                       ("cat", OneHotEncoder(handle_unknown="ignore"), ["city"])]),
    Ridge(alpha=1.0))
t0 = time.time(); ridge.fit(train[ALL], train.y); rows["M1 Ridge regression"] = (ridge.predict(val[ALL]), None)
print("ridge", round(time.time() - t0, 1), "s")

rf_feats = num  # RF on numeric features (+ city as integer code)
def rf_X(d):
    X = d[num].copy().fillna(-1); X["city_code"] = pd.Categorical(d.city, MODEL_CITIES).codes; return X
rf = RandomForestRegressor(n_estimators=150, max_depth=18, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=SEED)
t0 = time.time(); rf.fit(rf_X(train), train.y); rows["M2 Random forest"] = (rf.predict(rf_X(val)), None)
print("rf", round(time.time() - t0, 1), "s")

# Small grid for HGB on validation MAE
grid = []
for lr in [0.03, 0.05, 0.1]:
    for leaves in [15, 31, 63]:
        m = hgb(ALL, learning_rate=lr, max_leaf_nodes=leaves, max_iter=int(30 / lr))
        m.fit(prep_X(train, ALL), train.y)
        grid.append({"learning_rate": lr, "max_leaf_nodes": leaves, "max_iter": int(30 / lr),
                     "val_MAE": mean_absolute_error(val.y, m.predict(prep_X(val, ALL)))})
grid = pd.DataFrame(grid).sort_values("val_MAE")
best = grid.iloc[0].to_dict()
RESULTS["hgb_grid"] = grid.round(3).to_dict(orient="records")
print(grid.round(3))
BEST = dict(learning_rate=best["learning_rate"], max_leaf_nodes=int(best["max_leaf_nodes"]), max_iter=int(best["max_iter"]))
hgb_best = hgb(ALL, **BEST).fit(prep_X(train, ALL), train.y)
rows["M3 Gradient boosting (tuned)"] = (hgb_best.predict(prep_X(val, ALL)), None)

val_table = pd.DataFrame({k: metrics(val.y, v[0]) for k, v in rows.items()}).T
RESULTS["validation_table"] = val_table.round(4).reset_index().rename(columns={"index": "model"}).to_dict(orient="records")
val_table.round(3)

# %% [markdown]
# ### 4.3 Ablation study (validation set) — remove one feature group at a time from the tuned GBM

# %%
abl = []
full_mae = mean_absolute_error(val.y, rows["M3 Gradient boosting (tuned)"][0])
abl.append({"variant": "Full model", "n_features": len(ALL), "val_MAE": full_mae})
for g, cols in GROUPS.items():
    feats = [f for f in ALL if f not in cols]
    m = hgb(feats, **BEST).fit(prep_X(train, feats), train.y)
    abl.append({"variant": f"− {g}", "n_features": len(feats), "val_MAE": mean_absolute_error(val.y, m.predict(prep_X(val, feats)))})
for name, feats in {"Only lag1 + calendar": ["lag1"] + GROUPS["calendar"],
                    "Only lags + rolling": GROUPS["lags"] + GROUPS["rolling"]}.items():
    m = hgb(feats, **BEST).fit(prep_X(train, feats), train.y)
    abl.append({"variant": name, "n_features": len(feats), "val_MAE": mean_absolute_error(val.y, m.predict(prep_X(val, feats)))})
abl = pd.DataFrame(abl); abl["ΔMAE vs full"] = abl.val_MAE - full_mae
RESULTS["ablation"] = abl.round(3).to_dict(orient="records")
abl.round(3)

# %%
fig, ax = plt.subplots(figsize=(7, 3.4))
a2 = abl[abl.variant.str.startswith("−")].sort_values("ΔMAE vs full")
ax.barh(a2.variant, a2["ΔMAE vs full"], color=SERIES[1])
for i, v in enumerate(a2["ΔMAE vs full"]): ax.text(v + (0.03 if v >= 0 else -0.03), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
ax.axvline(0, color="#191919", lw=0.8); ax.grid(axis="y", visible=False)
ax.set_title("Ablation: increase in validation MAE when a feature group is removed"); ax.set_xlabel("Δ MAE (AQI points)")
plt.savefig("figures/fig9_ablation.png"); plt.show()

# %% [markdown]
# ### 4.4 Direct classifier vs "regress then bin"
# Since health advisories are issued by category, we also train a classifier directly on the 6 CPCB categories and compare macro-F1.

# %%
clf = HistGradientBoostingClassifier(categorical_features=[f == "city" for f in ALL], learning_rate=BEST["learning_rate"],
                                     max_leaf_nodes=BEST["max_leaf_nodes"], max_iter=BEST["max_iter"], min_samples_leaf=40,
                                     l2_regularization=1.0, early_stopping=False, random_state=SEED)
clf_bal = HistGradientBoostingClassifier(categorical_features=[f == "city" for f in ALL], learning_rate=BEST["learning_rate"],
                                     max_leaf_nodes=BEST["max_leaf_nodes"], max_iter=BEST["max_iter"], min_samples_leaf=40,
                                     l2_regularization=1.0, early_stopping=False, random_state=SEED, class_weight="balanced")
ytr_c = to_cat(train.y)
clf.fit(prep_X(train, ALL), ytr_c); clf_bal.fit(prep_X(train, ALL), ytr_c)
yv_c = to_cat(val.y)
cmp = {}
for name, pred in {"GBM regressor → binned": to_cat(rows["M3 Gradient boosting (tuned)"][0]),
                   "GBM classifier": clf.predict(prep_X(val, ALL)),
                   "GBM classifier (class-balanced)": clf_bal.predict(prep_X(val, ALL)),
                   "Persistence → binned": to_cat(val.lag1.values)}.items():
    cmp[name] = {"accuracy": accuracy_score(yv_c, pred), "macro_F1": f1_score(yv_c, pred, average="macro", labels=CATS, zero_division=0),
                 "recall_Severe": recall_score(yv_c == "Severe", np.asarray(pred) == "Severe", zero_division=0),
                 "recall_VeryPoor": recall_score(yv_c == "Very Poor", np.asarray(pred) == "Very Poor", zero_division=0)}
cmp = pd.DataFrame(cmp).T
RESULTS["classifier_comparison_val"] = cmp.round(4).reset_index().rename(columns={"index": "method"}).to_dict(orient="records")
cmp.round(3)

# %% [markdown]
# ### 4.5 Final evaluation on the untouched test set (Jan 2025 – Oct 2026)
# Final model = tuned GBM, **re-fit on train + validation** (2015–2024) with the hyper-parameters chosen above. Baselines and other models are refit the same way for a fair comparison.

# %%
trval = pd.concat([train, val])
final = {}
final["B0 Global mean"] = np.full(len(test), trval.y.mean())
final["B1 Persistence (tomorrow = today)"] = test.lag1.values
clim2 = trval.groupby(["city", "month"]).y.mean()
final["B2 Climatology (city x month mean)"] = test.set_index(["city", "month"]).index.map(clim2).values.astype(float)
ridge.fit(trval[ALL], trval.y); final["M1 Ridge regression"] = ridge.predict(test[ALL])
rf.fit(rf_X(trval), trval.y); final["M2 Random forest"] = rf.predict(rf_X(test))
hgb_final = hgb(ALL, **BEST).fit(prep_X(trval, ALL), trval.y)
final["M3 Gradient boosting (tuned)"] = hgb_final.predict(prep_X(test, ALL))
test_table = pd.DataFrame({k: metrics(test.y, v) for k, v in final.items()}).T
RESULTS["test_table"] = test_table.round(4).reset_index().rename(columns={"index": "model"}).to_dict(orient="records")
test_table.round(3)

# %%
# Is the GBM's improvement over persistence statistically significant? Paired test on absolute errors + bootstrap CI.
e_gbm = np.abs(test.y.values - np.clip(final["M3 Gradient boosting (tuned)"], 0, 500))
e_per = np.abs(test.y.values - test.lag1.values)
wsig = stats.wilcoxon(e_gbm, e_per)
rng = np.random.default_rng(SEED)
# block bootstrap by date to respect correlation across cities on the same day
dates = test.target_date.values; ud = np.unique(dates); idx_by_date = pd.Series(np.arange(len(test))).groupby(dates).apply(np.array)
bs = []
for _ in range(1000):
    pick = rng.choice(ud, len(ud)); ii = np.concatenate(idx_by_date.loc[pick].values)
    bs.append(e_per[ii].mean() - e_gbm[ii].mean())
RESULTS["significance_vs_persistence"] = {"MAE_gbm": float(e_gbm.mean()), "MAE_persistence": float(e_per.mean()),
    "MAE_reduction_pct": float((1 - e_gbm.mean() / e_per.mean()) * 100),
    "wilcoxon_p": float(wsig.pvalue), "block_bootstrap_CI95_MAE_gain": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
RESULTS["significance_vs_persistence"]

# %%
cm = confusion_matrix(to_cat(test.y), to_cat(final["M3 Gradient boosting (tuned)"]), labels=CATS)
cmn = cm / cm.sum(axis=1, keepdims=True)
fig, ax = plt.subplots(figsize=(5.6, 4.6))
ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1); ax.grid(False)
ax.set_xticks(range(6)); ax.set_xticklabels(CATS, rotation=35, ha="right"); ax.set_yticks(range(6)); ax.set_yticklabels(CATS)
for i in range(6):
    for j in range(6):
        ax.text(j, i, f"{cmn[i,j]*100:.0f}%\n({cm[i,j]})", ha="center", va="center", fontsize=7, color="#ffffff" if cmn[i, j] > 0.5 else "#191919")
ax.set_xlabel("Predicted category"); ax.set_ylabel("True category"); ax.set_title("Test confusion matrix (row-normalised)")
plt.savefig("figures/fig10_confusion.png"); plt.show()
RESULTS["test_confusion"] = cm.tolist()

# %% [markdown]
# ### 4.6 Error analysis (slide 16: "look at your model's outputs")

# %%
ta = test[["city", "target_date", "y", "lag1"]].copy()
ta["pred"] = np.clip(final["M3 Gradient boosting (tuned)"], 0, 500); ta["abs_err"] = (ta.y - ta.pred).abs()
ta["per_err"] = (ta.y - ta.lag1).abs(); ta["true_cat"] = to_cat(ta.y)
by_city = ta.groupby("city").agg(MAE=("abs_err", "mean"), persistence_MAE=("per_err", "mean"), mean_AQI=("y", "mean"), n=("y", "size"))
by_city["rel_MAE"] = by_city.MAE / by_city.mean_AQI
by_city = by_city.sort_values("MAE")
by_month = ta.groupby(ta.target_date.dt.month).agg(MAE=("abs_err", "mean"), persistence_MAE=("per_err", "mean"), mean_AQI=("y", "mean"))
by_cat = ta.groupby("true_cat").agg(MAE=("abs_err", "mean"), n=("y", "size"), mean_bias=("pred", "mean")).reindex(CATS)
by_cat["mean_bias"] = by_cat["mean_bias"] - ta.groupby("true_cat").y.mean().reindex(CATS)
r_mae = stats.spearmanr(by_city.mean_AQI, by_city.MAE)
RESULTS["error_by_city_best5"] = by_city.head(5).round(2).reset_index().to_dict(orient="records")
RESULTS["error_by_city_worst5"] = by_city.tail(5).round(2).reset_index().to_dict(orient="records")
RESULTS["error_by_month"] = by_month.round(2).reset_index().to_dict(orient="records")
RESULTS["error_by_true_cat"] = by_cat.round(2).reset_index().to_dict(orient="records")
RESULTS["spearman_cityMAE_vs_meanAQI"] = {"rho": float(r_mae.statistic), "p": float(r_mae.pvalue)}
if "Hyderabad" in by_city.index:
    RESULTS["hyderabad_test"] = by_city.loc["Hyderabad"].round(2).to_dict()
print(by_cat.round(1)); print(by_month.round(1))

# Big jumps: the model cannot foresee shocks (festivals, dust storms, rain). Look at errors when |AQI change| > 100
ta["jump"] = (ta.y - ta.lag1).abs() > 100
RESULTS["jumps"] = {"share_of_days": float(ta.jump.mean()), "MAE_on_jumps": float(ta[ta.jump].abs_err.mean()),
                    "MAE_otherwise": float(ta[~ta.jump].abs_err.mean())}
# Diwali 2025 (20 Oct 2025): Delhi window
dw = ta[(ta.city == "Delhi") & ta.target_date.between("2025-10-15", "2025-10-26")][["target_date", "y", "pred", "lag1"]]
RESULTS["delhi_diwali_2025"] = dw.assign(target_date=dw.target_date.dt.strftime("%Y-%m-%d")).round(0).to_dict(orient="records")
dw

# %%
fig, ax = plt.subplots(figsize=(9, 3.6))
d = ta[(ta.city == "Delhi") & ta.target_date.between("2025-09-01", "2026-02-28")].sort_values("target_date")
ax.plot(d.target_date, d.y, color=SERIES[0], label="Actual AQI")
ax.plot(d.target_date, d.pred, color=SERIES[1], label="GBM forecast (1 day ahead)")
for b, lab in zip([200, 300, 400], ["Poor", "Very Poor", "Severe"]):
    ax.axhline(b, color="#666666", lw=0.7, ls="--"); ax.text(d.target_date.iloc[0], b + 5, lab, fontsize=7, color="#666666")
ax.set_title("Delhi, Sep 2025 – Feb 2026 (test period): actual vs forecast"); ax.set_ylabel("AQI")
ax.legend(frameon=False, loc="upper right")
plt.savefig("figures/fig11_delhi_forecast.png"); plt.show()

fig, ax = plt.subplots(figsize=(9, 3.6))
d = ta[(ta.city == "Hyderabad") & ta.target_date.between("2025-09-01", "2026-02-28")].sort_values("target_date")
ax.plot(d.target_date, d.y, color=SERIES[0], label="Actual AQI")
ax.plot(d.target_date, d.pred, color=SERIES[1], label="GBM forecast (1 day ahead)")
ax.set_title("Hyderabad, Sep 2025 – Feb 2026 (test period): actual vs forecast"); ax.set_ylabel("AQI")
ax.legend(frameon=False, loc="upper right")
plt.savefig("figures/fig12_hyderabad_forecast.png"); plt.show()

# %%
# Permutation importance on a test subsample (which inputs does the final model rely on?)
sub = test.sample(20000, random_state=SEED)
pi = permutation_importance(hgb_final, prep_X(sub, ALL), sub.y, scoring="neg_mean_absolute_error", n_repeats=5, random_state=SEED, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=ALL).sort_values(ascending=False)
RESULTS["permutation_importance_top10"] = imp.head(10).round(3).to_dict()
fig, ax = plt.subplots(figsize=(6.5, 3.8))
top10 = imp.head(10)[::-1]
ax.barh(top10.index, top10.values, color=SERIES[0]); ax.grid(axis="y", visible=False)
ax.set_title("Permutation importance (test, increase in MAE)"); ax.set_xlabel("Δ MAE when feature is shuffled")
plt.savefig("figures/fig13_importance.png"); plt.show()
imp.round(3)

# %% [markdown]
# ### 4.7 Extension: how far ahead can we forecast? (horizons 1, 3, 7 days)

# %%
hz = []
for h in [1, 3, 7]:
    fh = build_features(df, horizon=h)
    tr_h = fh[fh.target_date <= "2024-12-31"]; te_h = fh[fh.target_date >= "2025-01-01"]
    m = hgb(ALL, **BEST).fit(prep_X(tr_h, ALL), tr_h.y)
    ph = m.predict(prep_X(te_h, ALL))
    cl = tr_h.groupby(["city", "month"]).y.mean()
    hz.append({"horizon_days": h, "GBM_MAE": mean_absolute_error(te_h.y, np.clip(ph, 0, 500)),
               "Persistence_MAE": mean_absolute_error(te_h.y, te_h.lag1),
               "Climatology_MAE": mean_absolute_error(te_h.y, te_h.set_index(["city", "month"]).index.map(cl).values.astype(float)),
               "GBM_CatAcc": accuracy_score(to_cat(te_h.y), to_cat(ph))})
hz = pd.DataFrame(hz)
RESULTS["horizons"] = hz.round(3).to_dict(orient="records")
fig, ax = plt.subplots(figsize=(6, 3.4))
for i, (col, lab) in enumerate([("GBM_MAE", "Gradient boosting"), ("Persistence_MAE", "Persistence"), ("Climatology_MAE", "Climatology")]):
    ax.plot(hz.horizon_days, hz[col], color=SERIES[i], marker="o", ms=6, label=lab)
ax.set_xticks([1, 3, 7]); ax.set_xlabel("Forecast horizon (days ahead)"); ax.set_ylabel("Test MAE"); ax.legend(frameon=False)
ax.set_title("Forecast error grows with horizon")
plt.savefig("figures/fig14_horizon.png"); plt.show()
hz.round(2)

# %% [markdown]
# ## 5. Save all results

# %%
def conv(o):
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, np.ndarray): return o.tolist()
    return str(o)
with open("results/results.json", "w") as f:
    json.dump(RESULTS, f, indent=1, default=conv)
test_table.round(4).to_csv("results/test_table.csv"); val_table.round(4).to_csv("results/validation_table.csv")
abl.round(4).to_csv("results/ablation.csv", index=False); by_city.round(3).to_csv("results/error_by_city.csv")
print("Saved.")

# %% [markdown]
# ## 6. Conclusions (see report for discussion)
# - The network grew from 22 to 300+ cities, so naive national averages are biased — we always compare fixed panels.
# - Winter (Nov–Jan) AQI in the Indo-Gangetic plain is roughly 3–4× its monsoon level (Delhi 351 in Nov vs 99 in Aug); southern cities are far cleaner and flatter.
# - The 2020 lockdown cut AQI in the large majority of cities (paired Wilcoxon, placebo year shows no such drop).
# - For next-day forecasting, yesterday's AQI is a very strong baseline; a gradient-boosting model with lags, rolling stats, calendar,
#   city and national-context features beats it significantly — the gain is largest in high-pollution months, and nearly all models fail on sudden shocks (festivals, dust storms, rain).
