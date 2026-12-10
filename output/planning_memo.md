# Planning memo - Drammen sustainability demand forecast
**Horizon:** 2021-12-27 to 2022-03-21 (13 weeks)  |  **Scope:** 45 buildings (43 scored), weekly grid-electricity import

## 1. Recommendation
Plan for about **6.04 GWh** of electricity import over the next 13 weeks (~181 t CO2e at an assumed 0.03 kg/kWh). Demand peaks in the week of **2022-01-24** at about 499 MWh. Load is heating-driven, so a cold spell is the main upside risk; the 80/95% intervals in the forecast CSV bound it.

## 2. Where to cut first
Sites ranked by forecast kWh above their category's median intensity (kWh/m2):

| Rank | Building | Category | 13-wk forecast (MWh) | Excess vs median (MWh) |
|---|---|---|---|---|
| 1 | 6414 | School | 309.2 | 214.3 |
| 2 | 6431 | School | 248.4 | 90.4 |
| 3 | 6444 | School | 275.0 | 64.4 |
| 4 | 6415 | Kindergarten | 62.9 | 44.3 |
| 5 | 6400 | School | 249.8 | 41.7 |

Bringing every site above its category median down to the median would save about **697 MWh** (20.9 t CO2e) over the horizon.

## 3. Method in brief
Weekly series per building, per category and in total (gaps <=6 h interpolated; weeks with <90% coverage imputed from the same week in adjacent years; Norwegian holidays and school breaks as features). Models: Bottom-up (pooled ML), ETS, ML lag-features, Model average, Pooled ML (all buildings), Prophet, SARIMAX-Fourier, Seasonal mean (multi-year), Seasonal naive, Weather-adj. naive. Rolling-origin backtest (4 origins x 13 weeks): three folds select the best model per segment, the final 13 weeks are an untouched hold-out. Intervals come from the chosen model's backtest errors. Category forecasts are reconciled so they add up to the total.

## 4. Accuracy against the success criteria
- **Beat the seasonal-naive baseline (target >= 70% of segments), 52-week test** (leave-one-fold-out selection over all four rolling origins): **4/5 categories (80%)** and **18/43 buildings (42%)** - NOT met.
- Same test on the single untouched hold-out (final 13 weeks of 2021): 2/5 categories (40%) and 20/43 buildings (47%). One 13-week window is a noisy test, which is why the 52-week test is the main one.
- **Overall MAPE of total demand (target < 15%):** hold-out **11.0%** (SARIMAX-Fourier; seasonal naive 10.0%) - MET. 52-week test: 12.0% vs 12.8% for seasonal naive. Mean category MAPE 10.2%, building-level WAPE 14.8%.

## 5. Where the forecast is least reliable, and why
- **Kindergarten** is the hardest category (hold-out MAPE 12.4%); errors are largest in **Jan** (mean 19.2%).
- **Small buildings:** 5 of 43 buildings have hold-out MAPE above 25%; individual kindergartens are noisy because opening days, occupancy and holiday closures dominate weekly use.
- **COVID-19 (2020):** closures (Mar-Jun 2020) distort the seasonal pattern. The models see these weeks replaced by the same week of other years; the seasonal naive baseline does not, which handicaps it in 2021. Restrictions in winter 2021 were only partly lifted, so Q1 2021 may not be a clean reference for Q1 2022.
- **Weather is unknown:** history is weather-normalised and forecasts assume normal temperature. 2020 vs 2021 shows how large the swings are (Q1 mean temperature +2.4 vs -2.2 degC, Q1 demand +27%). A colder-than-normal winter raises demand beyond the point forecast (see the scenario tab); this is the main reason for wide intervals.
- **Data quality:** buildings 6413 and 6428 were excluded (large gaps); 42 other weeks were imputed. Renovations or boiler changes noted in the metadata create level shifts the models cannot foresee.
- **Thin evidence for intervals:** 52 backtest weeks per segment is a small sample for 95% bounds.
- **Scope:** only grid electricity (ElImp). On-site solar, district heating or fuel are not in the data. The 0.03 kg CO2e/kWh factor is an assumption, not measured.
