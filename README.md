**Live website: [watershed-lwe3carmkq2mgurch5jurm.streamlit.app](https://watershed-lwe3carmkq2mgurch5jurm.streamlit.app)**

# WatershedShift

**Forecasting the 30-day change in storage at six California reservoirs: five versions of a public-data dataset, ten models compared under one leakage-safe evaluation, and a live website.**

[![CI](https://github.com/haaris-usman-saeed/watershed/actions/workflows/ci.yml/badge.svg)](https://github.com/haaris-usman-saeed/watershed/actions/workflows/ci.yml)

WatershedShift asks one question: **how much will storage at a reservoir change over the next 30 days?** It answers it for Shasta, Oroville, Folsom, New Melones, Don Pedro and McClure, from a Monday forecast origin, using only what was known on that Monday.

The forecast target is the **30-day change in storage, in percentage points (pp) of the reservoir's capacity**. A forecast of +5 pp means storage is expected to rise by 5% of capacity, not by 5 feet. At Shasta, 1 pp is about 45,500 acre-feet.

> This is a research prototype. The forecasts are statistical estimates of observed storage change. They do not simulate or advise reservoir operations, and they are not a flood, drought, water-supply or drinking-water safety tool. No forecast has yet been checked against outcomes that were in the future when it was issued.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/website_model_tests-dark.svg">
  <img alt="Bar chart. The frozen v2 HGB website model had a mean absolute error of 2.332 pp on the preregistered 2024-2025 test against 2.969 for the smoothed day-of-year baseline, and 2.355 against 2.882 on 2026." src="docs/figures/readme/website_model_tests-light.svg" width="100%">
</picture>

## The project in one minute

**What was built**
- **A daily dataset** for the six reservoirs, 2001-01-01 to 2026-11-20: 56,730 reservoir-days from CDEC storage, snow and flows, NASA POWER weather and NOAA GEFS forecast precipitation. It was rebuilt five times (v1 to v5) as each missing piece of the physical picture was added ([section 5](#5-how-the-project-grew-v1-to-v5)).
- **Ten forecasting models**, from "no change" to a neural network with the water balance built into it, all trained in v5 on the same dataset, folds and rows ([section 7](#7-the-models)).
- **A public website** that serves live 30-day forecasts from the frozen v2 gradient-boosting model, and a playground that replays the other nine models on past windows ([section 11](#11-using-the-website)).

**What was found**
1. **Every learned model beat the best seasonal baseline** on the confirmation folds (WY2016–2023, 2,500 forecasts). Ridge regression did not beat it on either test window.
2. **The water-balance LSTM (N4) had the lowest confirmation MAE**, 2.981 pp against 3.074 for gradient boosting (HGB v5), but the difference is not statistically established, and **no model is best in every window**.
3. **Two differences are supported** after correcting for multiple tests: HGB with every input group beats HGB on storage alone (−0.226 pp), and tuned HGB beats tuned Ridge (by 0.652 pp).
4. **Inflow and outflow mattered to the LSTM** (+0.343 pp error when removed) **but not to HGB** (+0.004 pp when added).
5. **Errors are several times larger when a reservoir fills fast** (≥ +10 pp in 30 days). There HGB v5 (8.833 pp) beat N4 (9.657 pp).
6. **HGB trained in 4.7 seconds** across the confirmation folds; N4 took 1,793 seconds for its three seeds.
7. **The website uses the frozen v2 HGB**, the only machine-learning model scored once on each test window on data it had never seen. It beat the seasonal baseline both times: 2.332 against 2.969 pp on the preregistered 2024–2025 test, and 2.355 against 2.882 pp on 2026 ([section 9](#9-which-model-the-website-uses-and-why)).

## Contents

- [At a glance](#at-a-glance)
- [1. Why this problem](#1-why-this-problem)
- [2. The six reservoirs](#2-the-six-reservoirs)
- [3. The physical system](#3-the-physical-system)
- [4. Data](#4-data)
- [5. How the project grew: v1 to v5](#5-how-the-project-grew-v1-to-v5)
- [6. How the models are evaluated](#6-how-the-models-are-evaluated)
- [7. The models](#7-the-models)
- [8. Results of the ten-model benchmark](#8-results-of-the-ten-model-benchmark)
- [9. Which model the website uses, and why](#9-which-model-the-website-uses-and-why)
- [10. Limitations](#10-limitations)
- [11. Using the website](#11-using-the-website)
- [12. Install and reproduce](#12-install-and-reproduce)
- [13. How live forecasts are produced](#13-how-live-forecasts-are-produced)
- [14. Prospective evaluation](#14-prospective-evaluation)
- [15. Data publication, attribution and terms](#15-data-publication-attribution-and-terms)
- [16. Project stages and what is frozen](#16-project-stages-and-what-is-frozen)
- [17. Where things are](#17-where-things-are)
- [18. Ownership and working rules](#18-ownership-and-working-rules)

## At a glance

| | |
|---|---|
| Question | Change in storage over the next 30 days, from a Monday forecast origin |
| Reservoirs | SHA, ORO, FOL, NML, DNP, EXC (combined reference capacity 14,408,353 acre-feet) |
| Target | 100 × (storage 30 days later − storage at the origin) / capacity at the origin, in pp |
| Data | CDEC storage, snow, inflow and outflow; NASA POWER weather; NOAA GEFS precipitation forecasts |
| Dataset (v5) | 2001-01-01 to 2026-11-20; 56,730 reservoir-days; 7,968 Monday modelling rows |
| Models compared | 4 baselines, Ridge, histogram gradient boosting (HGB), LSTM, GRU, TCN, water-balance-structured LSTM (N4) |
| Evaluation | Chronological water-year folds; tuning WY2012–2015, confirmation WY2016–2023; paired block bootstrap with Holm correction |
| Best on the confirmation folds | N4, MAE 2.981 pp (HGB v5 3.074; best baseline 4.108). The N4–HGB difference is **not established** |
| Website model | HGB[S,N,C,R] · frozen v2 artifact: scikit-learn `HistGradientBoostingRegressor` on storage, snowpack, season and reservoir, trained on targets before 2024-01-01 |
| Its one-shot tests | 2024–2025 (preregistered, 593 forecasts): **2.332 pp** against 2.969 for the best seasonal baseline, about **21% lower**; 95% bootstrap interval for the difference [−1.02, −0.35]. 2026 (251 forecasts): 2.355 against 2.882 |

## 1. Why this problem

The project started from a search for a problem where the people affected could benefit from a forecast and where the evaluation could be done honestly. Earlier candidates, including local trail-maintenance reports, had too few labelled examples to train and test a model reliably.

Hydrological records suit the task better:
- They are measured daily over decades, so there are long, continuous histories to learn from.
- The labels come directly from the measurements. The 30-day change is computed from two storage readings, so no manual labelling is needed.
- Each input has a known date, so it is possible to give a model only what would have been known on the forecast date, and then score it against what happened.

**Why 30 days.** A one-day forecast has little planning value, and much longer horizons add a great deal of uncertainty. Thirty days sits between the two.

**The objective.** The aim is not to replace the physical water balance. It is to test whether the information available on the forecast date contains enough signal to estimate the next 30 days of net storage change better than simple rules, such as "no change" or "the usual change for this time of year".

## 2. The six reservoirs

| Code | Reservoir | Operator (CDEC record) | Capacity used (acre-feet) |
|---|---|---|---|
| SHA | Shasta Lake | US Bureau of Reclamation | 4,552,000 |
| ORO | Lake Oroville | California DWR | 3,424,753 (3,537,577 before 2024-07-02) |
| FOL | Folsom Lake | US Bureau of Reclamation | 977,000 |
| NML | New Melones Lake | US Bureau of Reclamation | 2,400,000 |
| DNP | Don Pedro Reservoir | listed as USGS/USACE in CDEC's operator field | 2,030,000 |
| EXC | Lake McClure (Exchequer) | Merced Irrigation District | 1,024,600 |

Capacities are from the CDEC Daily Reservoir Storage Summary, retrieved 2026-11-21 (`public_data/.../ui_outputs/stations.csv`). Oroville's capacity changed when DWR adopted a new storage table on 2024-07-01; the daily CDEC series switches on 2024-07-02. Each target uses the capacity in force at its origin, and no 30-day window spans the change.

**Why six.** A small set keeps the data auditable by hand. These six differ in size, location and contributing river basin, which is enough to test whether one model can learn patterns across several reservoirs. They were chosen pragmatically, not as a representative sample of California's reservoirs, so the results may not hold elsewhere.

## 3. The physical system

**Key ideas**
- **Watershed:** the land area that drains into the reservoir. Rain and snow upstream matter, not only weather at the dam.
- **Snowpack and snow water equivalent (SWE):** snow stored over winter melts in spring and early summer and becomes inflow. SWE measures the water held in the snowpack.
- **Elevation versus storage:** elevation is water height; storage is volume. A change in a reservoir's survey table can change reported storage without any water moving, as at Oroville in 2024.
- **Storage above 100%:** reservoirs can briefly hold water above nominal capacity in flood surcharge space, so data cleaning uses a 110% plausibility limit rather than 100%.

**Water balance.** Storage S changes with inflow Q_in, release Q_out, precipitation on the lake P, evaporation E and other losses L (seepage, diversions):

```
dS/dt = Q_in(t) − Q_out(t) + P(t) − E(t) − L(t)

S(t+30) − S(t) = ∫ from t to t+30 of [Q_in − Q_out + P − E − L] du
               ≈ Σ over k = 1..30 of (Q_in,k − Q_out,k + P_k − E_k − L_k) · Δt,   Δt = 1 day
```

The equation is exact but not usable on its own for forecasting, because future releases are decisions made by operators for supply, environmental and flood-control reasons, and they are not public in advance. The models therefore learn net change from what is observable on the forecast date. One model (N4, section 7) builds this equation into its structure.

## 4. Data

### 4.1 Sources

| Source | What is used | Role |
|---|---|---|
| California Data Exchange Center (CDEC), sensor 15 | Daily reservoir storage, acre-feet, end of day | Prediction target and storage-history features |
| CDEC snow pillows, sensor 82 (adjusted) | Daily snow water content, inches; 51 candidate pillows, 3 to 11 core pillows per reservoir | Basin snow index, 14-day change, anomaly |
| CDEC sensors 76 and 23 | Daily reservoir inflow and outflow | Flow features for the v4/v5 models |
| NASA POWER daily point API (v2.10.5) | Precipitation (PRECTOTCORR), 2 m temperature (T2M), relative humidity (RH2M) | Weather at the dam point and over an upstream box |
| NOAA GEFS version 12, control member, 00Z on each origin Monday | Forecast precipitation for days 1–7 and 8–16 over the upstream box | Forecast-weather features (Model C, v5 models) |
| DWR water year types (WSIHIST) | Sacramento and San Joaquin Valley indices | Grouping results by wet and dry years only |
| ResOpsUS (Steyaert et al. 2022) | Independent storage records | Verification only, never a model input |

Links: CDEC data servlet https://cdec.water.ca.gov/dynamicapp/req/CSVDataServlet, station search https://cdec.water.ca.gov/dynamicapp/staSearch, storage summary https://cdec.water.ca.gov/reportapp/javareports?name=RES, NASA POWER https://power.larc.nasa.gov/docs/services/api/temporal/daily/.

**GEFS archive.** 1,313 Monday cycles were fetched by byte range, 64 precipitation messages each, with a SHA-256 per cycle. Cycles from 2001 to 2019 are **reforecasts**: they were produced later and never issued in real time, so they are labelled retrospective. Operational cycles start on 2020-09-24; there is no product from 2020-01-06 to 2020-09-21. One malformed cycle (2007-06-04) and four backfilled operational cycles are excluded, and an operational cycle is used only if every file was published within 32 hours of its start (`docs/v3/V3_REPORT.md`).

### 4.2 The final v5 dataset

| Quantity | Value |
|---|---|
| Date range | 2001-01-01 to 2026-11-20 |
| Reservoir-days | 56,730 (6 × 9,455); 50,400 before 2024 |
| Raw columns / engineered columns | 18 / 31 |
| Raw variables | 13: storage, capacity, SWE, six weather variables (three at the dam, three upstream), inflow, outflow and two GEFS forecast windows |
| Labelled daily origins (30-day target exists) | 56,363; 50,074 with a target before 2024 |
| Monday modelling rows | 7,968 |
| Monday rows in no evaluation window (the target crosses a boundary) | 48 |
| Format and size | Parquet; 2.1 MB raw, 8.9 MB engineered |

**Share of reservoir-days with an observed value** (full panel, `results/v5/dataset/missing_by_variable.csv`): storage 99.86%; SWE 98.19%; each weather variable, dam and upstream, 99.99%; inflow 98.22%; outflow 96.92%; GEFS days 1–7 96.82%. On Monday rows, GEFS is available for 96.8%.

### 4.3 Cleaning and verification

- **CDEC:** dates and units standardised; duplicates and incomplete records removed. **Missing values are never interpolated**, for inputs or targets.
- **Date convention:** the CDEC `DATE TIME` field is end-of-day storage. `OBS DATE` depends on the operator and caused a one-day shift in the original starter code.
- **Spikes:** candidates were checked against the independent elevation sensor. Two artifacts were removed; six flood-day extremes at Folsom were confirmed and kept.
- **Capacity change:** Oroville's 2024 storage-table change is handled as a series break (`data/series_breaks.csv`).
- **NASA POWER:** the −999 missing-value code becomes missing, and implausible readings are removed.
- **GEFS:** malformed and late-published cycles are excluded (section 4.1).
- **Raw downloads** are kept unmodified on the build machine, and `data/raw_manifest.jsonl` (tracked) lists each with its URL, retrieval time and SHA-256.

**ResOpsUS cross-check.** ResOpsUS is only partly independent: four of its six records (SHA, ORO, NML, EXC) come from CDEC. Details are in `results/v2/resopsus_check/report.md`.
- The two independent records agree with our dates: FOL (Bureau of Reclamation) is 99.6% identical on the same dates, and DNP (USGS gauge) agrees within a median of 0.04 pp.
- ResOpsUS's Oroville record is mostly offset by one day from our end-of-day dates.
- For McClure (EXC) the offset varies: aligned from about April 2003 to May 2014, one day off in 2001 to early 2003 and from July 2014.
- Both patterns match CDEC `OBS DATE` keying. The authors' intended convention is unknown, so this is not claimed as an error; it matters mainly for daily-resolution work.

### 4.4 Features

Model inputs are written with group codes, for example HGB[S,N,C,R]:

| Code | Group | Features |
|---|---|---|
| S | Storage | storage as % of capacity at t; changes over the previous 7, 30 and 60 days, in pp |
| N | Snow | basin SWE index at t−1; its 14-day change; its anomaly against a day-of-year climatology built only from earlier data |
| Wd | Dam weather (NASA POWER) | 7- and 30-day rain; 30-day mean temperature and humidity, all ending at t−7 |
| Wu | Upstream weather | the same four, averaged over the upstream-box grid cells |
| G | GEFS forecast | forecast precipitation for days t+1 to t+7 and t+8 to t+16 |
| Q | Flows | 7- and 30-day mean inflow and outflow, as % of capacity per day, up to t |
| C | Calendar | sin and cos of the day of year |
| R | Reservoir | one-hot reservoir indicator (tabular models) or a learned embedding (networks) |

The engineered quantities, with S storage, C capacity and Q flow in cubic feet per second (1 cfs for one day is 1.983471 acre-feet):

```
x_storage(t) = 100 · S(t) / C(t)
x_prev,k(t)  = 100 · (S(t) − S(t−k)) / C(t),     k ∈ {7, 30, 60}
x_Q(t)       = 100 · 1.983471 · Q_cfs(t) / C(t)
x_sin(t)     = sin(2π · DOY(t) / 365.25),   x_cos(t) = cos(2π · DOY(t) / 365.25)
y(t)         = 100 · (S(t+30) − S(t)) / C(t)                          (the target)
```

The website model uses 15 inputs: `storage_pct`, `prev7_pct`, `prev30_pct`, `prev60_pct`, `swe_basin_in`, `swe_change_14d_in`, `swe_anom_in`, `season_sin`, `season_cos` and six reservoir indicators (`results/v2/report_facts.md`, fact 7). HGB v5 uses 29 (`docs/v5/FEATURES.md`). The networks also receive missing-value masks.

## 5. How the project grew: v1 to v5

The dataset went through five versions. Each time, the previous one turned out to be missing something that matters physically, so the next added it.

| Version | What changed | Why | Main models |
|---|---|---|---|
| v1 | Storage and weather at the dam, 2018–2025 data | Start simple: two sources | Ridge, gradient boosting (frozen tag `v1-results`) |
| v2 | History extended back to 2001; snowpack (SWE) added; stricter cleaning, checked against ResOpsUS | The dataset was small, and it ignored snowmelt, a major source of spring inflow | Four HGB variants, Ridge, baselines; **the preregistered submission** |
| v3 | Weather over an upstream box; GEFS forecast precipitation | Heavy rain can fall in the mountains that feed a reservoir while the dam stays dry | Models B, B2 and C next to the frozen v2 model; one preregistered 2026 test |
| v4 | Daily sequences for neural networks; historical inflow and outflow added | Attention shifted from the inputs to how models learn: LSTM, GRU, TCN and a water-balance LSTM | LSTM, GRU, TCN and N4 |
| v5 | Everything consolidated into one dataset; every model retrained under the same folds, rows and rules | By v4, models had been trained on different datasets, so a difference could come from the algorithm or from the information it was given | All ten study models, plus tuned versions |

**Why flows came late.** Inflow and outflow are part of the water balance, but they were left out until v4 on purpose: reported inflow is partly derived from storage change and outflow, and future releases are unknown. Including them early risked a model that only echoes its inputs. They were added in v4 because the sequence models could use recent flow behaviour to learn how each reservoir responds.

**Why v5 exists.** The v5 dataset has 56,730 rows, 18 raw columns and a separate engineered table of 31 columns. All ten models were retrained on it so that they could be compared fairly, and so that the model for the website could be chosen on evidence. Where the versions overlap, the v5 run reproduced the earlier results to within 1.8e-15 pp (section 12.4).

## 6. How the models are evaluated

### 6.1 No information from the future

For a forecast made on Monday t, a model may use:
- storage up to t;
- snow up to t−1;
- observed weather up to t−7;
- GEFS forecasts only from the cycle issued at t, and only if it was published in time;
- training examples whose 30-day outcome was already known before the evaluation fold began.

These rules are tested by perturbing future data and checking that no prediction changes.

### 6.2 Splits and row counts

The data are split **chronologically, by water year (October to September)**, with an expanding training window: each fold trains on everything before it. Random splits would leak information, because neighbouring weeks are strongly correlated.

| Window | Water years / dates | Purpose | Test rows | Tabular training rows | Network training sequences |
|---|---|---|---|---|---|
| Tuning folds | WY2012–2015 | Choosing hyperparameters | 1,248 | 3,250–4,180 per fold | 10,536–13,811 per fold |
| Confirmation folds | WY2016–2023 | Comparing models (the primary comparison) | 2,500 | 4,498–6,686 per fold | 14,906–22,570 per fold |
| HELD | origins in 2024–2025 | v2's one-shot test | 593 | 7,076 | 23,944 |
| T26 | origins from 2026-01-05, targets up to 2026-11-20 | v3's one-shot test | 251 | 7,693 | 26,117 |

Notes:
- **Tabular models** (baselines, Ridge, HGB) train on weekly Monday rows. With frozen hyperparameters they use no separate validation rows.
- **Neural networks** train on daily sequences sampled every second day, to give more examples. Their 30-day input windows overlap heavily, so the sequences are not independent observations. Each fold also holds back the 365 days before it (about 2,000 sequences) for early stopping, to limit overfitting. Every network is trained with 3 random seeds, and its forecast is the mean of the three.
- **Every model is scored on the same Monday rows** in each window, so comparisons are paired.
- **v2's own development** used 16 expanding water-year folds, WY2008–2023: hyperparameters were tuned on WY2008–2015, and models were compared and selected on WY2016–2023. The table above is the v5 layout, which tunes on WY2012–2015.
- **The test windows have been seen.** HELD was v2's one-shot test and T26 was v3's. Any later model scored on them, including all v5 results there, is labelled **post-hoc** and is not used to pick a winner.

### 6.3 Metrics

MAE was fixed as the primary metric before any experiment. With error e_i = ŷ_i − y_i:

| Metric | Definition |
|---|---|
| Mean absolute error (MAE) | mean of \|e_i\| |
| Root mean squared error (RMSE) | square root of the mean of e_i²; weights large misses more |
| Mean bias error | mean of e_i; negative means under-prediction |
| R² | 1 − Σe_i² / Σ(y_i − ȳ)² |
| Median and maximum absolute error | median and maximum of \|e_i\| |
| Skill against the seasonal baseline | 1 − MAE_model / MAE_DOY |
| MAE difference against the reference HGB | MAE_model − MAE_HGB,ref |
| 90% interval coverage and width | share of outcomes inside [ℓ_i, u_i], and the mean of u_i − ℓ_i |

Training time, prediction time and parameter counts were also compared.

### 6.4 Is a difference real?

A lower MAE on one sample does not prove a model is better. Differences are tested with:
- **Paired comparisons:** d_i = \|y_i − ŷ_A,i\| − \|y_i − ŷ_B,i\| on the same rows.
- **Moving-block bootstrap over origin dates**, with all six reservoirs on a date resampled together, because weekly 30-day forecasts overlap and are correlated. Blocks of 5, 9 and 13 weeks; 2,000 replicates; seed 42.
- **Holm correction** within each family of planned comparisons, because running many tests raises the chance of a false positive.

A difference counts as **supported** only if the 95% intervals at all three block lengths exclude zero and the Holm-adjusted p-value is below 0.05. Otherwise it is reported as **not established**.

## 7. The models

Models are named as Algorithm[input groups] · training regime, so "HGB[S,N,C,R] · frozen v2 artifact" means histogram gradient boosting on storage, snow, calendar and reservoir inputs, using the saved v2 model.

### 7.1 The ten study models

| # | Model | How it predicts | v5 run |
|---|---|---|---|
| 1 | Persistence | No change: ŷ = 0 | BL-PERS |
| 2 | Trend extrapolation | The last 30 days repeat: ŷ = 100 · (S(t) − S(t−30)) / C(t) | BL-TREND |
| 3 | Monthly seasonal mean | Average past 30-day change for that reservoir and calendar month | BL-MONTH |
| 4 | Smoothed day-of-year (DOY) seasonal | Weighted average of past changes, with Gaussian weights w = exp(−d² / (2 · 15²)) on circular calendar distance d in days | BL-DOY |
| 5 | Ridge regression | Linear model with an L2 penalty on large coefficients; inputs standardised; penalty chosen per fold by leave-one-out cross-validation from 20 values between 0.01 and 1,000 | A-RIDGE, Ridge[all] |
| 6 | Histogram gradient boosting (HGB) | Trees added one at a time, each correcting the current errors: F_m(x) = F_m−1(x) + η · h_m(x). Inputs are binned (at most 255 bins); squared-error loss | HGB-V5, HGB[all] |
| 7 | LSTM | Reads a 30-day daily sequence; forget, input and output gates control a memory cell: c_t = f_t ⊙ c_t−1 + i_t ⊙ c̃_t | A-N1 |
| 8 | GRU | Like the LSTM with two gates and no separate memory cell: h_t = (1 − z_t) ⊙ h_t−1 + z_t ⊙ h̃_t | A-N2 |
| 9 | TCN | Stacked dilated convolutions (dilations 1, 2, 4, 8; kernel 3), giving a 31-day receptive field | A-N3 |
| 10 | Water-balance-structured LSTM (N4) | An LSTM encoder reads the history; a decoder predicts daily inflow, release (≥ 0) and losses (≥ 0) for the next 30 days and sums them, plus a small correction bounded at ±1 pp: ΔS₃₀ = Σ (Q̂_in,k − Q̂_out,k − L̂_k) + ε̂ | A-N4, N4 wb_noaux[all] |

[all] = [S,N,Wd,Wu,G,Q,C,R]. Models 5–10 in this table use the same full information and frozen settings, and are refit on each fold. Every v5 run is in `src/v5/registry.py`.

**Why each model.** Ridge was chosen over plain least squares because the 7-, 30- and 60-day storage changes are correlated. HGB handles non-linear relationships between snowmelt, weather and storage. The recurrent networks test whether the recent trajectory carries information beyond current conditions. The GRU tests whether a lighter network does as well. The TCN tests whether convolutional pattern-matching over the sequence helps. N4 tests whether building the water balance into the model's structure helps.

**Neural network training.** The networks are trained with the quantile (pinball) loss, L_τ(y, ŷ) = max[τ(y − ŷ), (τ − 1)(y − ŷ)], for nine quantiles τ ∈ {0.025, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.975}. The median gives the point forecast, and the outer quantiles give uncertainty ranges. Architecture details are in `docs/v4/ARCHITECTURE.md` and `docs/v4/N4_PLAN.md`.

### 7.2 The website model

The website forecasts with **HGB[S,N,C,R] · frozen v2 artifact**:
- scikit-learn `HistGradientBoostingRegressor`, learning rate 0.03, 150 iterations, no depth limit, at least 30 samples per leaf, L2 regularisation 1.0, random state 42;
- inputs: the 15 listed in section 4.4 (storage, snowpack, season, reservoir; no weather);
- trained once on the 7,076 rows with targets before 2024-01-01, then frozen;
- a season-conditional 90% interval (`sym_season`) from the 90th percentile of out-of-fold absolute errors on WY2008–2023.

It is the same model as v2's "HGB SWE no weather" and v3's Model A. On the website it appears as "HGB (frozen v2)" on the forecast page and "Hybrid gradient boosting (v2)" / "HGB v2" on the research and backtesting pages. It is a different model from HGB v5 (Model 6 above), which uses all input groups.

## 8. Results of the ten-model benchmark

All errors are MAE in pp of capacity unless stated. Every number comes from files written by the code: `results/v5/RESULTS_TABLES.md`, `results/v5/metrics/`, `results/v5/stats/` and `docs/v5/RESULTS.md`. Nothing in this section is deployed. The figures are drawn from the same files by `python -m src.readme_figures`.

### 8.1 Ten models, four windows

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/ten_models_mae-dark.svg">
  <img alt="Four panels of horizontal bars, one per evaluation window, showing the MAE of the ten models. The GRU is lowest on the tuning folds (2.064), N4 on the confirmation folds (2.981) and 2024-2025 (2.262), and the LSTM on 2026 (2.162). The four baselines have the highest errors." src="docs/figures/readme/ten_models_mae-light.svg" width="100%">
</picture>

| # | Model | Tuning WY2012–15 (1,248) | Confirmation WY2016–23 (2,500) | HELD 2024–25 (593), post-hoc | T26 2026 (251), post-hoc |
|---|---|---|---|---|---|
| 1 | Persistence | 4.380 | 5.761 | 5.782 | 5.945 |
| 2 | Trend extrapolation | 3.426 | 5.167 | 4.793 | 5.189 |
| 3 | Monthly seasonal | 3.331 | 4.209 | 2.977 | 2.904 |
| 4 | Smoothed DOY seasonal | 3.263 | 4.108 | 2.969 | 2.882 |
| 5 | Ridge[all] | 2.605 | 3.671 | 3.231 | 3.077 |
| 6 | HGB v5, HGB[all] | 2.212 | 3.074 | 2.267 | 2.441 |
| 7 | LSTM[all] | 2.169 | 3.145 | 2.310 | **2.162** |
| 8 | GRU[all] | **2.064** | 3.067 | 2.284 | 2.383 |
| 9 | TCN[all] | 2.234 | 3.306 | 2.383 | 2.260 |
| 10 | N4[all] | 2.094 | **2.981** | **2.262** | 2.169 |
| – | Website model, HGB[S,N,C,R] | | 3.160 (per-fold refit) | 2.332 (frozen artifact, preregistered) | 2.355 (frozen artifact, evaluated once) |

The baselines' HELD figures, and the website model's HELD and 2026 figures, reproduce the preregistered results exactly; every other HELD and T26 number is post-hoc.

**No model is best everywhere.** The GRU leads on the tuning folds, N4 on confirmation and HELD, and the LSTM on 2026. Every learned model beats the DOY baseline on the confirmation folds, but Ridge[all] does not on either test window.

**Other measures, confirmation folds (2,500 rows)**

| # | Model | RMSE | Bias | R² | Median AE | Max AE | Skill vs DOY | Conformal 90% coverage / width | Training time, all folds (s) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Persistence | 8.089 | −0.529 | −0.004 | 4.091 | 39.53 | −0.402 | 0.870 / 23.15 | – |
| 2 | Trend | 7.960 | +0.039 | 0.028 | 2.979 | 60.92 | −0.258 | 0.863 / 21.79 | – |
| 3 | Monthly | 6.261 | −0.577 | 0.398 | 2.764 | 36.53 | −0.025 | 0.868 / 17.03 | – |
| 4 | DOY | 6.152 | −0.570 | 0.419 | 2.604 | 36.35 | 0.000 | 0.868 / 16.49 | – |
| 5 | Ridge[all] | 5.779 | −0.373 | 0.487 | 2.290 | 43.50 | +0.106 | 0.859 / 13.57 | 0.15 |
| 6 | HGB v5 | 4.991 | −0.198 | 0.618 | 1.688 | 33.48 | +0.252 | 0.868 / 12.29 | 4.7 |
| 7 | LSTM | 5.242 | −0.728 | 0.578 | 1.682 | 34.49 | +0.234 | 0.862 / 12.60 | 895 |
| 8 | GRU | 5.119 | −0.601 | 0.598 | 1.653 | 33.96 | +0.253 | 0.858 / 12.07 | 761 |
| 9 | TCN | 5.397 | −0.796 | 0.553 | 1.777 | 34.34 | +0.195 | 0.859 / 13.05 | 3,770 |
| 10 | N4 | 4.988 | −0.711 | 0.618 | 1.568 | 34.35 | +0.274 | 0.863 / 12.05 | 1,793 |

**Best learned model per metric on the two test windows** (post-hoc): MAE, N4 2.262 (2024–25) and LSTM 2.162 (2026); RMSE, HGB v5 3.634 and TCN 3.391; R², HGB v5 0.777 and TCN 0.796; median AE, HGB v5 1.252 and LSTM 1.166; skill, N4 23.8% and LSTM 25.0%; 90% interval width, N4 12.87 and 12.48 pp.

### 8.2 Is any difference real?

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/planned_comparisons-dark.svg">
  <img alt="Dot-and-interval chart of eight planned comparisons on the confirmation folds. Only P7 (HGB v5 minus storage-only HGB, -0.226 pp) and T2 (tuned Ridge minus tuned HGB v5, +0.652 pp) are supported; the comparisons of each network with HGB v5 are not established." src="docs/figures/readme/planned_comparisons-light.svg" width="100%">
</picture>

Paired moving-block bootstrap with Holm correction (section 6.4). Negative values favour the first model. Source: `results/v5/stats/`.

| ID | Comparison | Difference (pp) | 95% CI, 9-week blocks | Holm p | Verdict |
|---|---|---|---|---|---|
| P1 | HGB v5 − HGB[S,N,C,R] | −0.086 | [−0.245, +0.055] | 1.000 | not established |
| P3 | LSTM − HGB v5 | +0.071 | [−0.120, +0.246] | 1.000 | not established |
| P4 | GRU − HGB v5 | −0.007 | [−0.206, +0.167] | 1.000 | not established |
| P5 | TCN − HGB v5 | +0.231 | [+0.022, +0.432] | 0.238 | not established |
| P6 | N4 − HGB v5 | −0.093 | [−0.292, +0.078] | 1.000 | not established |
| P7 | HGB v5 − storage-only HGB[S,C,R] | **−0.226** | [−0.382, −0.080] | **0.040** | **supported** |
| P8 | N4 water-balance − N4 direct | −0.081 | [−0.153, −0.012] | 0.238 | not established |
| T2 | tuned Ridge[all] − tuned HGB v5 | **+0.652** | [+0.337, +0.959] | **0.006** | **supported: HGB better** |

The full families (including P2 and T1–T6) are in `docs/v5/RESULTS.md`, section 5. On the post-hoc windows, N4 − HGB v5 was −0.005 pp on HELD and −0.272 pp on 2026 (Holm p 0.084): not established. Tuning changed no model's confirmation MAE by more than 0.05 pp.

On 2026, the LSTM beat HGB v5 by 0.278 pp (Holm p 0.016), but 2026 is post-hoc and on 2024–2025 the same comparison went the other way (+0.043 pp), so it is not used to choose a model.

### 8.3 Which inputs helped (ablation)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/ablation-dark.svg">
  <img alt="Horizontal bars of the change in confirmation MAE for five input changes: add snowpack to HGB -0.140, add GEFS -0.113, add flows +0.004, remove flows from the LSTM +0.343, add every input group to storage-only HGB -0.226 (the only supported change)." src="docs/figures/readme/ablation-light.svg" width="100%">
</picture>

Each row changes one group of inputs while keeping the algorithm fixed.

| Change | Change in MAE (pp) | Verdict |
|---|---|---|
| Add snowpack to HGB: HGB[S,C,R] → HGB[S,N,C,R] | −0.140 | not established (p = 0.099) |
| Add GEFS to the reference HGB: → HGB[S,N,G,C,R] | −0.113 | not established (p = 0.096) |
| Add flows to the reference HGB | +0.004 | no gain |
| Remove flows from the LSTM (without GEFS) | +0.343 | all three CIs exclude 0 (unadjusted) |
| Add everything to the storage-only HGB: HGB[S,C,R] → HGB v5 | −0.226 | **supported** (P7, Holm p = 0.040) |

Flows matter for the LSTM but not for HGB, probably because HGB already sees the 7- and 30-day storage changes, which approximately equal the summed net flow over the same windows. No single addition is established on its own; only the combined addition is.

### 8.4 Results by hydrological condition

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/conditions-dark.svg">
  <img alt="Dot plot of MAE by condition for the seasonal baseline, HGB v5 and N4. Rapid filling: 12.03, 8.83 and 9.66. Rapid drawdown: 7.01, 4.69 and 4.46. Other weeks: 2.84, 2.19 and 1.98. Dry years: 3.33, 2.45 and 2.24. Wet years: 5.40, 4.11 and 4.21." src="docs/figures/readme/conditions-light.svg" width="100%">
</picture>

Source: `results/v5/metrics/confirmation_WY2016-2023_by_regime.csv` and `..._by_wy_class.csv`. MAE in pp.

| Condition | Rows | DOY baseline | HGB v5 | N4 | Website model HGB[S,N,C,R] (refit) |
|---|---|---|---|---|---|
| Rapid filling (≥ +10 pp in 30 days) | 281 | 12.026 | **8.833** | 9.657 | 9.238 |
| Rapid drawdown (≤ −10 pp) | 140 | 7.006 | 4.690 | **4.463** | 4.622 |
| Other weeks | 2,079 | 2.843 | 2.187 | **1.979** | 2.240 |
| Dry years (below normal, dry, critical) | 1,558 | 3.330 | 2.450 | **2.239** | 2.609 |
| Wet years (wet, above normal) | 942 | 5.396 | 4.107 | 4.207 | **4.070** |

Errors are several times larger during rapid filling, which matters most for flood management. There the HGB models do better than N4. N4 under-predicts more on average (bias −0.711 against −0.198 for HGB v5).

### 8.5 Cost

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/readme/training_time-dark.svg">
  <img alt="Horizontal bars on a log scale of total training time over the confirmation folds: Ridge 0.15 s, HGB v5 4.7 s, GRU 761 s, LSTM 895 s, N4 1,793 s, TCN 3,770 s." src="docs/figures/readme/training_time-light.svg" width="100%">
</picture>

- **Training time on the confirmation folds** (totals; networks sum 3 seeds on 9 parallel single-thread workers, so hardware use differed): Ridge 0.15 s, HGB v5 4.7 s, GRU 761 s, LSTM 895 s, N4 1,793 s, TCN 3,770 s.
- **Controlled benchmark** (`results/v5/compute_benchmark.csv`, one thread, nothing else running): HGB v5 trains in 0.26 s on the largest fold; N4 takes 26.8 s per fit, about 100 times longer, and needs 3 fits.
- **Size:** N4 has 50,340 parameters; HGB v5 has 150 trees with about 4,650 leaves.

## 9. Which model the website uses, and why

The website forecasts with the **frozen v2 HGB**, HGB[S,N,C,R] · frozen v2 artifact (section 7.2). It is not the model with the lowest MAE in the benchmark tables.

- **It is the only machine-learning model scored just once on each test period, on data it had never seen** (the 2024–2025 run was preregistered), and it beat the seasonal baseline both times: 2.332 against 2.969 pp in 2024–2025, and 2.355 against 2.882 pp in 2026.
- **The lower MAEs of the neural networks are not established.** N4's advantage over HGB v5 is not significant on the confirmation folds, and its test-window numbers are post-hoc. Choosing a model from test windows that have already been seen would be selection on the test set.
- **HGB is better on some measures:** lower RMSE and higher R² on 2024–2025, better accuracy during rapid filling, and less systematic under-prediction.
- **It is far cheaper:** seconds to train, against about half an hour for N4's three seeds.

N4 stays the leading research model. It will replace the HGB on the website only if it is frozen and then beats it on forecasts scored prospectively (section 14).

### 9.1 The preregistered test: 2024–2025 (n = 593, evaluated once)

Source: `results/v2/final/metrics.json`. The model and the decision rule were fixed and committed (`docs/preregistration.md`) before this run.

| Model | v1 (data 2018–2025) | v2 (data 2001–2025) |
|---|---|---|
| Main model | Gradient boosting, storage + weather: 2.81 | **HGB[S,N,C,R]: 2.332** |
| Smoothed DOY seasonal (strongest baseline, chosen on development data) | n/a | 2.969 |
| Monthly seasonal | 3.16 | 2.977 |
| 30-day trend | 4.80 | 4.793 |
| Persistence | 5.79 | 5.782 |
| 90% interval coverage, mean width | 96.3%, 20.0 pp | 92.1%, 13.1 pp |

- **v2 main model minus the strongest baseline: −0.64 pp.** 95% CI [−1.02, −0.35] (5-week blocks), [−1.07, −0.34] (9), [−1.10, −0.34] (13). All exclude zero.
- **v1's main model minus its best baseline:** −0.34 pp, 95% CI [−0.80, +0.03] (5 weeks); not established.
- **v2 against v1**, paired on 571 rows with identical targets: −0.47 pp, CI [−0.68, −0.29] (5 weeks).
- **In acre-feet:** an error of 2.3 pp at Shasta is about 105,000 acre-feet.
- **Folsom intervals are too narrow:** only about 75% of Folsom's outcomes fell inside the nominal 90% interval. The other five reservoirs range from 91% to 99%.

**Disclosure.** The 2024–2025 period had already been evaluated for v1 before v2 was designed. v2 was selected on pre-2024 data only, but the earlier test results had been seen, so this run is additional evidence rather than a fully independent replication. Most of the gain over v1 comes from the longer, corrected training record: an HGB with v1's features on 2001+ data scored 2.32. The separate value of adding snow or weather is not established on the development folds.

### 9.2 The preregistered 2026 test (251 forecasts, evaluated once)

Source: `results/v3/final/metrics.json`; plan in `docs/v3/PREREGISTRATION_V3.md`.

| | A (frozen v2) | A (v3 refit) | B (+ dam weather) | B2 (+ upstream weather) | C (+ GEFS) | Smoothed DOY baseline |
|---|---|---|---|---|---|---|
| MAE | 2.355 | 2.349 | 2.339 | 2.364 | 2.316 | 2.882 |
| 90% interval coverage | | 0.94 | 0.94 | 0.93 | 0.94 | |

- **All three preregistered hypotheses are not established.** H1, C beats A: −0.033 pp, 95% CI −0.17 to +0.12 (5-week blocks). H2, B beats A: −0.010 pp. H3, B2 beats B: +0.025 pp, the wrong sign.
- Every model's MAE was 0.53–0.57 pp below the baseline's, but with 42 weekly origins this is not established on 2026 alone.
- Folsom's 90% ranges covered only 69–74% of 2026 outcomes.

## 10. Limitations

- **Future releases are unknown.** Operator decisions drive most short-term storage change, and the models see only their past effects.
- **The test periods have been seen.** 2024–2025 and 2026 were used by earlier versions, so the v5 results on them are post-hoc.
- **Small test samples.** 2026 has only 42 weekly origins. Weekly 30-day forecasts overlap, and the six reservoirs move together, so the effective sample is much smaller than the row count: the confirmation folds contain 417 origin dates, or about 97 non-overlapping 30-day windows per reservoir.
- **Six reservoirs only.** The results may not hold for other reservoirs or regions.
- **Intervals are miscalibrated per reservoir.** Folsom's 90% ranges covered only about 75% of outcomes in 2024–2025 and 69–74% in 2026, while New Melones' covered 98%. Coverage is measured, not guaranteed.
- **Everything is a backtest so far.** No forecast has been scored against outcomes that were in the future when it was issued.
- **The data are retrospective.** CDEC values are provisional and can be revised; snow sensor 82 is an adjusted, after-the-fact product; NASA POWER archives are MERRA-2-based while near-real-time values come from GEOS-IT; GEFS before 2020 are reforecasts. None of these is an as-of-time archive.
- **Spatial approximations.** The snow index is an average of point pillows, not basin snow volume. NASA POWER is grid-cell weather, and the upstream boxes are rectangles, not delineated watersheds.
- **Scope.** The project covers tabular and sequence forecasting of storage. There is no satellite imagery, no CNN, no reservoir-siting analysis and no operational capability.

## 11. Using the website

Open https://watershed-lwe3carmkq2mgurch5jurm.streamlit.app. The pages are:

| Page | What it shows |
|---|---|
| Overview | The project in brief, the latest observed storage and a guide to the pages |
| Reservoir explorer | Daily storage history for each reservoir |
| Backtesting | The frozen v2 model's 2024–2025 test predictions against what happened, per reservoir, with an inspector for single forecasts |
| Model and research | Test scores, per-reservoir errors, interval coverage, bootstrap intervals, inputs, data sources, assumptions and limitations |
| 30-Day Forecast | Live forecasts from the frozen v2 HGB, and the issued record |
| Model playground | The other nine study models against the HGB, on past windows only |

### 11.1 Generating a forecast

Open **30-Day Forecast**, choose a reservoir in the **Generate a forecast (HGB, frozen v2)** tab and press **Generate Forecast**. The site:
1. fetches the latest CDEC storage and snow observations, or uses a shared cache if they are recent enough (CDEC is re-checked at most every 6 hours);
2. picks the latest Monday with complete data as the forecast origin;
3. runs the frozen v2 HGB.

It shows:
- storage at the origin, and the predicted change in pp and acre-feet;
- the projected storage on day 30 with a 90% range;
- the origin, issue time, target date and days remaining;
- the dates of the observations used, and any freshness warnings;
- the model's track record (2024–2025 and 2026 MAE against the seasonal baseline);
- a JSON download of the forecast.

**The straight line on the chart is a guide only.** The model predicts only the day-30 value. The dashed line from today's storage to that value, and the shaded wedge to the 90% range, show direction and size; they are not a forecast of the path in between, which can rise and fall.

**What the 90% range means.** In the model's historical tests, for the same season, the actual outcome fell inside a range this wide about 90% of the time. Its future coverage is not guaranteed, and at Folsom the ranges have been too narrow (the page shows a warning).

**When a new forecast appears.** A new origin becomes available each Monday, once CDEC has reported that day's end-of-day storage, usually by Tuesday or Wednesday.

**Why a forecast can be unavailable.** CDEC did not respond, or the recent storage or snow observations are missing or too old. An older forecast is never shown in its place.

**The Issued record tab** shows the forecast issued on 2026-11-22, which is immutable and listed in `docs/v3/issued_forecast_ledger.jsonl`.

### 11.2 Model playground

The playground compares the ten study models on three past windows:
- **confirmation folds WY2016–2023** (2,500 forecasts);
- **2024–2025** (593 forecasts, post-hoc);
- **2026** (251 forecasts, post-hoc).

Pick a window and a model to see its MAE, bias and skill against the day-of-year baseline; paired bootstrap tests against the HGB; all ten models side by side; breakdowns by reservoir, water-year type and storage regime; and a **replay** of any past 30-day forecast at any reservoir.

In the playground, Model 6 is the website model: the per-fold refit HGB[S,N,C,R] on the confirmation folds, and the frozen v2 artifact on 2024–2025 and 2026. The replays read `results/v5/playground/retro_predictions.csv` (3,344 rows of predictions and outcomes, with no flow, weather or snow values). **None of these models makes live forecasts.**

### 11.3 Running the site locally

```bash
streamlit run app.py
```

Use `WATERSHED_DATA_DIR=app/sample_data` to run on the **synthetic** UI fixtures, which are shown under a synthetic-data banner. The UI data contract is in `docs/UI_CONTRACT.md`, and deployment is described in `docs/v3/DEPLOYMENT.md`.

## 12. Install and reproduce

### 12.1 Install (verified on macOS, Python 3.14.5)

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt    # exact versions of the verified run: requirements-lock.txt
```

The neural-network work (v4, v5) uses a separate environment with PyTorch 2.15.0:

```bash
python3.14 -m venv .venv-v4
.venv-v4/bin/pip install -r requirements-v4.txt
```

### 12.2 Reproduce v2 end to end

Internet access is needed for steps 1 to 3. The whole run takes about 10 minutes.

```bash
python -m src.fetch --start 2001-01-01 --end 2025-12-31        # 1. CDEC storage + NASA POWER -> data/raw/ (unmodified bytes)
python -m src.fetch_snow --start 2001-01-01 --end 2025-12-31   # 2. CDEC snow pillows -> data/raw/snow/
python -m src.fetch_wsihist                                    # 3. DWR water year types (descriptive grouping only)
# optional verification: python -m src.fetch_resopsus && python -m src.compare_resopsus  (299 MB download)
python -m src.build_dataset                                    # 4. offline raw -> data/processed/ + audit + outputs/stations.csv, history_daily.csv
python -m src.features                                         # 5. weekly table + snow basin index
python -m src.experiments                                      # 6. rolling water-year development evaluation (pre-2024 data only)
python -m src.dev_report                                       # 7. results/v2/development/report.md
python -m src.train_v2 --final                                 # 8. preregistered v2 held-out run -> results/v2/final/, outputs/
python -m pytest -q tests                                      # 9. tests
python -m src.contract outputs                                 # 10. validate UI contract
python -m src.make_bundle                                      # 11. deterministic private bundle -> dist/
python -m src.make_bundle --verify dist/watershedshift_v2_bundle.tar.gz
python -m src.ui_export                                        # 12. additive UI metadata + dist/outputs_v2_ui.zip (local only)
python -m src.report_facts --check                             # 13. report facts match the evidence
```

- **Step 8** refuses to run unless `docs/preregistration.md` is committed and the hashes of the config and code match it. Re-running it with the identical frozen configuration is allowed, to check reproducibility; it prints `headline identical to first run: True`. A different configuration needs explicit owner approval.
- **Step 12** must be re-run after any rerun of step 8, because step 8 rewrites `outputs/` without the additive handoff keys.
- **CDEC sometimes returns empty responses.** The fetchers retry and cache completed requests, so they can be re-run safely.
- `ASSESSORS.md` explains how to check the bundle and checksums and rerun the frozen evaluation.

### 12.3 v3 models

```bash
python -m src.v3_gefs --history          # GEFS basin precipitation, about 20 GB streamed, small CSV kept
python -m src.v3_power --end YYYY-MM-DD  # NASA POWER dam points and upstream-box cells
python -m src.v3_dataset                 # private weekly table (CDEC-derived)
python -m src.v3_experiment --dev        # development folds WY2008-2025, model-specific intervals
```

`python -m src.v3_experiment --final` was the one preregistered 2026 test and is guarded; it is not rerun.

### 12.4 v4 and v5 (neural networks and the ten-model benchmark)

All commands use `.venv-v4`. The full sequences are in `docs/v4/README.md` and `docs/v5/README.md`.

```bash
.venv-v4/bin/python -m src.v5.flows_ext --fetch                          # CDEC flows, 2024-01-01 to 2026-11-20 (network)
.venv-v4/bin/python -m src.v5.data                                       # panel and features, checked against v4 and v3
.venv-v4/bin/python -m src.v5.accounting                                 # dataset and training-row accounting
.venv-v4/bin/python -m src.v5.run tabular --which dev                    # frozen tabular models and baselines
./data/v5/chain.sh                                                       # networks, search, selection, tuned models, retrospective windows
.venv-v4/bin/python -m src.v5.run tuned --which tune --workers 9 --threads 1
OMP_NUM_THREADS=1 .venv-v4/bin/python -m src.v5.compute                  # controlled timing benchmark
.venv-v4/bin/python -m src.v5.report                                     # tables, statistics and figures
```

The v5 run reproduced the earlier versions: the HGB[S,N,C,R] refit matches the frozen v2 artifact on 2024–2025 to 1.8e-15 pp, and v3 Models A, B and B2 match on 2026 to 1.8e-15 (`docs/v5/RESULTS.md`, section 2). The offline tests use synthetic data and need no PyTorch: `.venv/bin/python -m pytest -q tests/test_v5.py`.

### 12.5 README figures

```bash
python -m src.readme_figures      # docs/figures/readme/<name>-light.svg and -dark.svg
```

The figures are drawn only from the committed files in `results/v2/final/`, `results/v3/final/` and `results/v5/`; nothing is fitted. `tests/test_readme.py` checks that the README's benchmark table and figure links match those files.

### 12.6 Checks run in CI

```bash
python -m pytest -q tests
python -m src.contract app/sample_data
python -m src.v3_release --check
python -m src.make_forecast_fixture && git diff --exit-code app/sample_data/forecast_snapshot.json
```

CI also checks the frozen v2 file hashes against `results/v2/final/RUN_RECORD.json` (`.github/workflows/ci.yml`).

## 13. How live forecasts are produced

**The model.** `python -m src.forecast_model --build` refits the frozen model from the same code path as `src.train_v2`, the same 7,076 training rows, hyperparameters, feature order and snow climatology. It saves the artifact only if the refit reproduces all 593 archived 2024–2025 test predictions within 1e-9 pp; the measured difference is 1.8e-15 pp. No 2024–2025 outcome is used for fitting. A model card records the training cutoff, feature order, config hash, source commit, the SHA-256 of every training input and of the artifact, and loading checks that hash before anything is unpickled.

**The deployed bundle.** The public site downloads the model from GitHub Release `models-2026-11-22` (pre-release), file `watershedshift_models_7ad581d9f585.tar.gz`, and refuses it unless its SHA-256 matches the pinned value (`docs/PROJECT_HANDOFF.md`, section 7).

**Observations required** (all CDEC, no weather):
- daily storage (sensor 15) on the origin t and on t−7, t−30 and t−60;
- the basin snow index (sensor 82, mean of the frozen core pillows, with at least two-thirds reporting) on t−1 and t−15.

If any is missing, that reservoir's forecast is refused.

**The origin and target.** The origin is the latest Monday, on or before the issue date minus one day, that has all inputs; Mondays up to 14 days old are considered, and an origin more than 7 days old is flagged stale. The target is exactly origin + 30 days and must be after the issue date.

**From the command line** (needs the private processed data for the build step, and access to cdec.water.ca.gov):

```bash
python -m src.forecast_model --build     # once; --verify re-checks it later
python -m src.forecast_live              # refresh CDEC, build features, score, write the record
```

`src.forecast_live` downloads about two years of storage and SWE into `data/live/<issue date>/` with a fetch log, cleans them with the unchanged historical rules, builds the 15 inputs without needing any future storage, and writes a record to `forecasts/records/<forecast id>.json` that is never overwritten. `--offline <dir>` rebuilds from cached downloads; `--as-of` sets an earlier issue date, never a future one.

**The first real-world run (2026-11-22)** produced forecasts for all six reservoirs: five from origin 2026-11-16 to target 2026-12-16, and Don Pedro from 2026-11-09 (flagged stale, because fewer than two of its three core pillows had reported). All 14 downloads matched their logged SHA-256. The record is published unmodified in `public_data/watershedshift-public-data-2026-11-22.2/issued_forecasts/`.

**The public site** was checked on 2026-11-27: Generate Forecast worked for all six reservoirs (origin 2026-11-23, target 2026-12-23), and the playground replays worked in all three windows (`docs/PROJECT_HANDOFF.md`, section 9).

**Why this is not an operational tool.** The model knows only recent storage, snowpack and season. It does not represent planned releases, flood-control rules, demands or precipitation forecasts; it has not been validated prospectively; recent snow values may still be revised; the capacity is assumed unchanged through the target date; and projections outside 0–100% of capacity are shown unclipped and flagged.

## 14. Prospective evaluation

Forecasts issued before their outcomes exist are scored under a fixed protocol: `docs/prospective/PROTOCOL.md`, version 1.0, merged on 2026-11-24, before the first target date (2026-12-09).

- **What is scored:** official weekly forecasts (Monday origin, all six reservoirs, models A, B, B2 and C), issued manually with no scheduler; and the forecasts issued on 2026-11-22, reported separately. Visitor forecasts from the website are never scored.
- **When:** provisional scores from target + 2 days, for monitoring (the first are due from 2026-12-11 for Don Pedro and 2026-12-18 for the others); settled scores from target + 30 days, used in every analysis.
- **Preregistered:** Model A (the frozen v2 model) against a fixed seasonal baseline, and the coverage of its 90% intervals, on the first 52 official weeks. B, B2 and C are secondary comparisons.

The reference scorer verifies the protocol's registered hashes, refuses records not in a ledger and scores that come too early, and writes write-once score files:

```bash
python -m src.prospective score forecasts/records/<record>.json --stage provisional
```

```bash
python -m src.prospective summary
```

## 15. Data publication, attribution and terms

**Publication policy.** `config/data_release_policy.json` (version 2026-11-27.1) sets what may be published, and the deployed site enforces it.
- CDEC storage and snow: raw and derived data and public display are authorized by the owner as of 2026-11-22, on permission the owner reports receiving from DWR/CDEC and the operators.
- CDEC inflow and outflow: derived products and display only (for example the playground's predictions), not raw files; authorized by the owner on 2026-11-27.
- These permissions are owner-reported and **not yet archived** in the repository (`docs/DATA_PUBLICATION_AUDIT.md`, sections 7 and 8). No licence for CDEC data beyond that permission has been verified.

**Public datasets.** `public_data/watershedshift-public-data-2026-11-22.2/` contains the cleaned CDEC storage and snow, weather, feature tables, research predictions and the issued forecasts, each with a manifest entry, checksum and attribution. Releases are write-once; a correction is a new version.

**Licence.** The repository has no licence or citation file yet. Ask the owner before reusing the code or results.

**CDEC** (required wording):
> Data from the California Data Exchange Center (CDEC), California Department of Water Resources (https://cdec.water.ca.gov). Reservoir records relayed by CDEC originate with the reservoir operators (US Bureau of Reclamation, California DWR, Merced Irrigation District and the Don Pedro operators). Values are provisional and subject to revision; no endorsement by DWR or the operators is implied.

**NASA POWER** (requested acknowledgement):
> The data was obtained from the National Aeronautics and Space Administration (NASA) Langley Research Center (LaRC) Prediction of Worldwide Energy Resources (POWER) Project funded through the NASA Earth Science Directorate Applied Science Program.

**NOAA GEFS:**
> NOAA NCEP Global Ensemble Forecast System version 12 (GEFSv12), via the NOAA Open Data Dissemination program on AWS. Basin aggregates are derived by WatershedShift and are not unaltered NOAA data; no NOAA endorsement is implied.

**ResOpsUS** (verification only): Steyaert, Condon, Turner and Voisin (2022), *Scientific Data*, DOI 10.1038/s41597-022-01134-7. Zenodo record 5893641, CC BY 4.0; kept locally and not redistributed.

No data provider endorses this project.

## 16. Project stages and what is frozen

New work never alters an earlier stage.

| Stage | What it is | Status |
|---|---|---|
| v1 | First pipeline and results (2018–2025 data) | Frozen, git tag `v1-results` |
| **v2 (the submission)** | "HGB SWE no weather", preregistered and evaluated once on 2024–2025 (n = 593): MAE 2.332 against 2.969 for the smoothed seasonal baseline | **Frozen.** The model, configuration, preregistration and results never change (`docs/preregistration.md`, `results/v2/final/`) |
| 30-day research forecast | The frozen v2 model applied to live CDEC data; first issued record 2026-11-22 | Immutable record in `docs/v3/issued_forecast_ledger.jsonl` |
| v3 | Models B, B2 and C; one preregistered 2026 test (251 rows) | Frozen. All three hypotheses not established |
| Prospective evaluation | Scoring of forecasts issued before their outcomes | Protocol v1.0 in effect since 2026-11-24 |
| v4 | Neural sequence models and N4 (`src/v4/`, `docs/v4/`) | Research code; development results only |
| v5 | The consolidated dataset and the ten-model benchmark (`src/v5/`, `docs/v5/`) | Research; test-window results are post-hoc; nothing deployed |
| Website | Frozen v2 HGB forecasts, plus the Model playground | Checked on the public URL on 2026-11-27 |

## 17. Where things are

| What | Where |
|---|---|
| Current state, open problems, priorities | `docs/PROJECT_HANDOFF.md` |
| Checkpoint log | `STATUS.md` |
| Data provenance, verification and cleaning rules | `data/provenance.md`, `data/coverage_table.md` |
| v1 results | `results/v1/` (tag `v1-results`) |
| v2 preregistration | `docs/preregistration.md`, `config/v2_frozen.json` |
| v2 development and held-out results | `results/v2/development/report.md`, `results/v2/final/` |
| Source-linked report facts | `results/v2/report_facts.md`, `results/v2/report_facts.json` |
| v3 plan, report, deployment | `docs/v3/`, `results/v3/` |
| v4 neural networks and N4 | `docs/v4/`, `results/v4/` |
| v5 benchmark: plan, features, results | `docs/v5/`, `results/v5/` (tables, statistics, figures, row accounting) |
| Model playground data | `results/v5/playground/`, `src/v5/playground.py` |
| README figures | `docs/figures/readme/`, `src/readme_figures.py` |
| Live forecast service | `src/v3_service.py`, `src/forecast_model.py`, `src/forecast_live.py`, `docs/FORECAST_IMPLEMENTATION.md` |
| Prospective protocol and issuing | `docs/prospective/` |
| Publication rights and policy | `docs/DATA_PUBLICATION_AUDIT.md`, `config/data_release_policy.json` |
| Public datasets | `public_data/` |
| UI and its data contract | `app.py`, `app/`, `docs/UI_CONTRACT.md` |
| Guide for assessors | `ASSESSORS.md` |
| Reproducibility record | `docs/reproducibility.md` |
| Relation to prior work | `docs/originality_check.md` |
| Rules for coding agents | `CLAUDE.md` |

Large data, models and outputs (`data/raw`, `data/processed`, `data/live`, `data/v3` to `data/v5`, `models/`, `forecasts/`, `outputs/`, `dist/`) are git-ignored and kept only on the trusted build machine.

## 18. Ownership and working rules

- The owner makes every scientific, publication and merge decision.
- Engineering owns `src/`, `tests/`, `data/`, `results/`, `config/` and the engineering documents. The UI owner owns `app.py`, `app/` and `.streamlit/`.
- Frozen models are never retrained, frozen files are never edited, and the one-shot evaluations are never rerun. Issued records and public releases are immutable.
- Analyses of the test windows after they were seen are labelled post-hoc, and no model is selected on them.
- Every behaviour change gets an offline test.

The full rules are in `CLAUDE.md`; the agent prompts are in `PROMPTS.md`.
