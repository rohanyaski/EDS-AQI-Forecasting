# Dataset: CPCB daily city AQI bulletins (May 2015 – Oct 2026)

File: `cpcb_aqi_bulletins.csv` · 543,294 rows · 6 columns · ≈ 22 MB · 328 cities · 2015-05-01 → 2026-10-25

## Source
- **Original publisher:** Central Pollution Control Board (CPCB), Ministry of Environment, Forest and Climate Change, Government of India. CPCB publishes a *National Air Quality Index* bulletin as a PDF every day: <https://cpcb.nic.in/AQI_Bulletin.php>
- **Parsed version used here:** UrbanEmissions.info, <https://github.com/urbanemissions-info/AQI_bulletins>, file `data/Processed/AllIndiaBulletinsMaster2026_openrefined.csv`, retrieved 28 Nov 2026.

## Collection process
1. Each day CPCB publishes the 24-hour average AQI for every city with continuous ambient air-quality monitoring stations (CAAQMS). A city's AQI is the average of its stations' AQIs. A station's AQI is the maximum sub-index over the measured pollutants (PM2.5, PM10, NO₂, SO₂, CO, O₃, NH₃, Pb).
2. UrbanEmissions.info downloaded every daily bulletin PDF since May 2015, extracted the tables, and harmonised city names with OpenRefine.
3. We cloned their repository and used the master CSV as-is. All further cleaning is done in Section 1 of the notebook and is fully reproducible.

## Schema

| Column | Type | Description |
|---|---|---|
| `date` | date (YYYY-MM-DD) | Bulletin date |
| `city` | string | City name |
| `no_stations` | int | Number of monitoring stations that reported. **0 = not printed** (early 2015–16 bulletins); treated as missing. |
| `aqi_category` | string | CPCB category as printed: Good / Satisfactory / Moderate / Poor / Very Poor / Severe |
| `aqi` | int (0–500) | City-average AQI |
| `prominent_pollutant` | string | Pollutant(s) with the highest sub-index; may be a comma-separated list, e.g. `PM10, PM2.5` |

## CPCB AQI categories

| AQI | Category | Health impact (CPCB) |
|---|---|---|
| 0–50 | Good | Minimal impact |
| 51–100 | Satisfactory | Minor breathing discomfort to sensitive people |
| 101–200 | Moderate | Breathing discomfort to people with lung/heart disease, children, older adults |
| 201–300 | Poor | Breathing discomfort to most people on prolonged exposure |
| 301–400 | Very Poor | Respiratory illness on prolonged exposure |
| 401–500 | Severe | Affects healthy people; serious impact on those with existing disease |

## Data-quality checks (from the notebook)

| Check | Rows affected | Action |
|---|---|---|
| Unparseable dates | 0 | none |
| Duplicate (city, date) | 0 | none |
| AQI outside 0–500 | 0 | none |
| Printed category ≠ band of printed AQI | 268 | Trust numeric AQI and recompute category |
| `no_stations = 0` | 140 | Set to missing |

## Licence and use
CPCB bulletins are public information published by the Government of India. The parsed dataset is redistributed by UrbanEmissions.info on GitHub. We include a copy here only so the analysis is reproducible. Please cite both sources if you reuse it.
