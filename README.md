# Sustainability Demand Forecasting – Drammen Buildings

<p align="center">
  <img src="sustainability-banner.png" alt="Sustainability Demand Forecasting" width="100%">
</p>

Forecast the next 13 weeks of electricity demand across 45 public buildings in Drammen, Norway. Compare forecasting models using rolling-origin backtesting, select the best-performing model for each segment, and turn forecasts into practical energy and emissions reduction priorities.

## Project Overview

This project develops an end-to-end energy demand forecasting and planning application using real building-level electricity and weather data from the COFACTOR Drammen dataset.

It combines data cleaning, exploratory analysis, time-series forecasting, model evaluation, interactive visualisation, energy simulation and planning recommendations.

**Main application:** `energy_forecast_app.py`

### Key Features

- Hourly electricity data cleaning and weekly aggregation.
- Missing-value, duplicate and outlier analysis.
- Norwegian holiday and seasonal pattern analysis.
- Building-level, category-level and total demand forecasting.
- Seasonal Naive, weather-adjusted Naive, seasonal mean, ETS, SARIMAX, Prophet and Gradient Boosting models.
- Rolling-origin backtesting and model comparison.
- Best-model selection for each segment.
- 80% and 95% prediction intervals.
- Interactive Streamlit dashboard.
- Animated energy-demand simulation.
- Schematic 3D building digital twin.
- Temperature, price and efficiency scenario analysis.
- Building prioritisation and planning table.
- Automatically generated planning memo in Markdown format.

## Forecasting Methodology

### 1. Data Preparation

- Process hourly electricity import measurements (`ElImp`).
- Examine missing readings and duplicate timestamps.
- Identify unusual consumption values and data gaps.
- Incorporate Norwegian holidays and seasonal patterns.
- Aggregate hourly measurements into weekly kWh.
- Prepare building-level, category-level and total demand series.

### 2. Forecasting Models

| Model | Purpose |
|---|---|
| Seasonal Naive | Baseline forecasting |
| Weather-adjusted Naive | Weather-sensitive baseline |
| Multi-year Seasonal Mean | Historical seasonal comparison |
| ETS | Exponential smoothing |
| SARIMAX | Seasonal forecasting with weather variables |
| Prophet | Optional forecasting model |
| Gradient Boosting | Machine learning with lag features |
| Model Average | Combination of model predictions |

The machine-learning approach includes individual-series and pooled-building modelling.

### 3. Model Evaluation

- Rolling-origin backtesting.
- Four forecast origins with a 13-week horizon each.
- MAPE and forecast bias evaluation.
- Best-model selection for each segment.
- 80% and 95% prediction intervals.
- Comparison against the seasonal naive baseline.

### 4. Interactive Dashboard

The Streamlit application provides:

- Overall electricity demand overview.
- Building-wise consumption analysis.
- Category-level comparisons.
- Historical trends and seasonal patterns.
- Actual versus predicted demand.
- 13-week forecasting visualisations.
- Model performance comparisons.

### 5. Energy Simulation and 3D Digital Twin

- Animated electricity demand visualisation.
- Building-level energy comparisons.
- Seasonal demand peak exploration.
- Interactive schematic 3D building representation.

**Note:** Building positions are schematic, and building heights are estimated using available floor-area information. They are not actual geographic coordinates or architectural models.

### 6. Planning and Scenario Analysis

- Rank buildings according to energy-saving opportunities.
- Explore temperature, electricity price and efficiency-programme scenarios.
- Reconcile category forecasts with total demand.
- Generate a building prioritisation table.
- Estimate emissions reductions using a documented emissions-factor assumption.

## Project Evaluation

The following are the project targets. Actual results should be reported after validating the generated outputs.

| Evaluation criterion | Target | Actual result |
|---|---:|---:|
| Categories beating seasonal naive | At least 70% | Pending |
| Buildings beating seasonal naive | At least 70% | Pending |
| Total demand forecast MAPE | Below 15% | Pending |

Forecasting performance will be reported honestly. Seasonal naive may remain competitive for buildings with stable operating schedules.

## Dataset

**Dataset:** COFACTOR Drammen Buildings

**Original source:** https://zenodo.org/records/14752397

Dataset characteristics:

- 45 public buildings in Drammen, Norway.
- Hourly electricity and weather measurements.
- Historical observations beginning in 2018.
- Individual building files with varying data coverage.
- Original data supplied in semicolon-separated TXT files.

The original dataset is not included in this repository. Download it from the original source and place it in the project directory as required by the application.

### Dataset Limitations and Assumptions

The original internship brief describes a fictional Mumbai renewable energy developer with electricity, water, fuel and emissions records.

The selected real-world dataset has a different scope:

- It represents public buildings in Drammen, Norway.
- The project focuses on electricity demand and available weather measurements.
- Norwegian holidays are used instead of Diwali and Holi.
- Water consumption and diesel generator records are not included.
- Emissions are estimated using an assumed factor of 0.03 kg CO₂e/kWh, not direct emissions measurements.
- Price elasticity of -0.10 is an assumption.
- Future weather uncertainty is considered when interpreting forecasts.

The project does not present the dataset as Mumbai facility data or claim that unavailable measurements were collected.

## Project Structure

```text
Sustainability-Demand-Forecasting/
│
├── energy_forecast_app.py
├── Sustainability_Demand_Forecasting_Final_Updated.docx
├── requirements.txt
├── README.md
├── LICENSE
│
├── data/
│   ├── raw/
│   │   └── Cofactor_Drammen_Buildings_45_v3.zip
│   │
│   └── ├── quality_report
│       ├── weekly_building
│       └── weekly_segment
│
└── output/
    ├── backtest_results/
    ├── forecast_all/
    ├── metrics/
    ├── nested_cv/
    ├── planning_memo.md
    ├── planning_table/
    ├── summary.json
    ├── temp_sensitivity/
    │
    └── images/
        ├── 01_dashboard.png
        ├── 02_forecast_analysis.png
        ├── 03_trend_and_seasonality.png
        ├── 04_forecast_engine.png
        ├── 05_3d_digital_twin.png
        ├── 06_energy_simulation.png
        ├── 07_planning_table_part1.png
        ├── 08_planning_table_part2.png
        └── 09_planning_memo.png
```

*Note: The file extensions of the processed and output spreadsheet files are omitted here because they were not visible in the supplied folder listing.*

## Generated Outputs

| File | Purpose |
|---|---|
| `backtest_results` | Forecast backtesting results |
| `forecast_all` | Forecast outputs for all segments |
| `metrics` | Model evaluation metrics |
| `nested_cv` | Cross-validation results |
| `planning_memo.md` | Generated planning report |
| `planning_table` | Building prioritisation results |
| `summary.json` | Forecast summary information |
| `temp_sensitivity` | Temperature sensitivity analysis |

## Processed Data

| File | Purpose |
|---|---|
| `quality_report` | Data-quality assessment |
| `weekly_building` | Weekly building-level measurements |
| `weekly_segment` | Weekly aggregated segment measurements |

## Installation and Setup

### Requirements

- Python 3.13
- pip
- Windows, Linux or macOS

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/Sustainability-Demand-Forecasting.git
```

### 2. Open the project directory

```bash
cd Sustainability-Demand-Forecasting
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place the downloaded COFACTOR archive in the project directory, following the path expected by the application.

### 5. Run the Streamlit application

```bash
python -m streamlit run energy_forecast_app.py
```

The first run prepares the data and generates forecasting outputs. Processing time depends on the computer and selected models.

### 6. Build outputs without opening the website

```bash
python energy_forecast_app.py --build
```

## Where Forecasts May Be Less Reliable

Potential limitations include:

- Unknown future weather conditions.
- Unusual consumption patterns during the COVID-19 period.
- Small buildings with noisy demand patterns.
- Incomplete historical measurements.
- Limited backtesting history for prediction interval calibration.

Buildings 6413 and 6428 are identified for exclusion in the project specification. Their exclusion must be confirmed and documented in the actual data-processing results.

## Technology Stack

- Python 3.13
- Pandas
- NumPy
- Matplotlib
- Plotly
- Streamlit
- Statsmodels
- Scikit-learn
- Prophet (optional)

## Project Visualizations

The following images showcase the application dashboard, forecasting models, energy analysis, simulations and planning outputs.

### Dashboard

![Dashboard](output/images/01_dashboard.png)

### Forecast Analysis

![Forecast Analysis](output/images/02_forecast_analysis.png)

### Trend and Seasonality

![Trend and Seasonality](output/images/03_trend_and_seasonality.png)

### Forecast Engine

![Forecast Engine](output/images/04_forecast_engine.png)

### 3D Digital Twin

![3D Digital Twin](output/images/05_3d_digital_twin.png)

### Energy Simulation

![Energy Simulation](output/images/06_energy_simulation.png)

### Planning Table – Part 1

![Planning Table Part 1](output/images/07_planning_table_part1.png)

### Planning Table – Part 2

![Planning Table Part 2](output/images/08_planning_table_part2.png)

### Planning Memo

![Planning Memo](output/images/09_planning_memo.png)

## License

### Source Code

This project's original source code is licensed under the **MIT License**.

You are free to use, modify and distribute the original project code under the terms of that license.

### Dataset

The COFACTOR Drammen dataset is distributed under the **Creative Commons Attribution 4.0 International (CC BY 4.0)** license.

Dataset attribution must be retained when using or redistributing the data. The dataset's license is separate from the MIT License covering this project's original code.

- MIT License: https://opensource.org/license/mit
- Creative Commons Attribution 4.0: https://creativecommons.org/licenses/by/4.0/
- Dataset source: https://zenodo.org/records/14752397

## Project Objective

The goal is to demonstrate a complete and reproducible energy forecasting workflow that transforms real building-level measurements into demand forecasts, model comparisons and practical energy-planning insights.
