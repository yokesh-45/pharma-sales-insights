# Pharma Sales Insights

End-to-end analytics project on six years of daily pharmaceutical sales: data validation, forecasting with backtesting, anomaly detection, a composite business health index, a Streamlit app with an LLM-assisted (read-only) SQL question box, and a three-page Power BI dashboard.

> Portfolio project. Data: *Pharma Sales Data* by Milan Zdravkovic (Kaggle), licensed CC BY-NC 4.0.

## Highlights

- **8 ATC drug groups**, 2,106 daily observations (2014-01-02 to 2019-10-08), cleaned and validated in DuckDB.
- **Forecasting:** SARIMAX with yearly Fourier terms and a holiday flag, backtested per drug against a seasonal-naive baseline (same weekday, 364 days earlier). For N02BE the model reaches **28.5% WAPE vs 42.0%** for the baseline on the held-out 60 days.
- **Anomaly detection (N02BE):** Isolation Forest and robust z-score (MAD) on SARIMAX residuals. **39 days flagged, 10 flagged by both methods.**
- **Business health index (N02BE):** monthly composite of growth, stability and anomaly rate, scored 0-100 with At risk / Watch / Healthy bands.
- **Ask the data:** Gemini writes a SQL query, a read-only guard validates it, and the result is explained in plain language. If Gemini is unavailable, keyword rules take over.
- **Power BI dashboard** with DAX measures (YoY growth, forecast vs actual, WAPE, anomaly counts, status colours).

## Dashboard

| Executive Sales Overview | Sales Forecast & Model Backtesting | Anomaly Detection & Business Health Index |
|---|---|---|
| ![Overview](docs/overview.png) | ![Forecast](docs/forecast.png) | ![Anomalies](docs/anomalies_health.png) |

Streamlit app, "Ask the data" tab:

![Ask the data](docs/streamlit_ask.png)

The Power BI file (`Pharma_sales_Analysis.pbix`) and the CSVs it was built from are in [`reports/powerbi/`](reports/powerbi/).

## Tech stack

| Area | Tools |
|---|---|
| Data and SQL | Python, Pandas, NumPy, DuckDB |
| Statistics and forecasting | Statsmodels (SARIMAX, Ljung-Box), SciPy |
| Machine learning | Scikit-learn (Isolation Forest), Optuna |
| LLM | Google Gemini API (prompted for concise, business-friendly explanations) |
| App | Streamlit |
| BI | Power BI Desktop, DAX |
| Testing | pytest (SQL guard and ask engine) |

## Project structure

```
sales-insights-copilot/
├── app/
│   ├── app.py              # Streamlit app (5 tabs)
│   ├── ask_engine.py       # Gemini SQL generation, explanation, rule-based fallback
│   └── sql_guard.py        # Read-only SQL validation and sandboxed connection
├── src/
│   ├── 01_load_and_profile.py
│   ├── 02_clean_validate.py
│   ├── 03_eda.py
│   ├── 04_forecast.py
│   ├── 05_forecast_v2.py   # compares seasonal naive, weekly SARIMAX, Fourier SARIMAX
│   ├── 06_optuna_tune.py
│   ├── 07_anomaly.py
│   ├── 08_holiday_model.py
│   ├── 09_health_index.py
│   ├── 10_check_gemini.py
│   └── 11_export_powerbi.py # exports CSVs for Power BI
├── tests/                  # test_sql_guard.py, test_ask_engine.py
├── notebooks/
├── reports/
│   ├── powerbi/            # Pharma_sales_Analysis.pbix and the CSVs behind it
│   ├── validation_report.md
│   ├── optuna_stability.csv
│   └── ...                 # anomaly and health index CSVs, figures
├── docs/                   # dashboard screenshots used in this README
├── requirements.txt
└── README.md
```

## Method

**Data validation.** Missing values, duplicate dates, date continuity and zero-sales days are checked before modelling. See [`reports/validation_report.md`](reports/validation_report.md).

**Forecasting.** SARIMAX(2,0,2) with six yearly Fourier pairs and a holiday flag. Parameters were tuned with Optuna for N02BE, and stability across runs is reported in [`reports/optuna_stability.csv`](reports/optuna_stability.csv). Every drug is backtested on its last 60 days and compared with a seasonal-naive baseline using WAPE, which stays meaningful when daily values are zero.

**Anomaly detection.** One-step-ahead residuals from the tuned model are scored with a robust z-score (median and MAD) and an Isolation Forest. Isolation Forest stability is checked across five seeds. The strongest outlier is 2016-12-30 (161 units against about 56 expected).

**Health index.** `0.4 x growth + 0.3 x stability + 0.3 x anomaly rate`, each component scaled to 0-100. Bands: At risk below 40, Watch 40-70, Healthy above 70. Weights and thresholds are assumptions, not learned.

**Ask the data.** The LLM only produces SQL. The query passes through a read-only guard before it runs in a sandboxed DuckDB connection, and a session limit caps Gemini calls.

## Forecast backtest results (last 60 days)

| Drug group | Model WAPE | Seasonal-naive WAPE | Reliability |
|---|---|---|---|
| N02BE (paracetamol type) | 28.5% | 42.0% | OK |
| M01AB (diclofenac type) | 41.6% | 52.6% | OK |
| N02BA (aspirin type) | 40.2% | 54.9% | OK |
| M01AE (ibuprofen type) | 45.1% | 57.2% | OK |
| N05B (anxiolytics) | 42.8% | 53.8% | OK |
| R06 (antihistamines) | 49.0% | 73.4% | OK |
| N05C (hypnotics, sedatives) | 132.4% | 136.1% | Low (indicative only) |
| R03 (airway disease drugs) | 112.7% | 173.2% | Low (indicative only) |

## Limitations

- Anomaly detection and the health index are built for **N02BE only**.
- Model parameters were tuned for N02BE and reused for the other drugs without retuning.
- The holiday calendar was inferred from N02BE zero-sales days and is not verified for other drugs.
- Drugs with many zero days (N05C, R03) fit a Gaussian model poorly. Their forecasts are flagged as indicative only.
- The backtest uses a single 60-day window (August to October 2019), so it is a rough check.
- Health index weights and thresholds are assumptions. Holiday months can score low because of anomaly flags.
- Data ends on 2019-10-08, so 2019 is a partial year.

## Run it locally

```bash
git clone https://github.com/officalyokesh/pharma-sales-insights.git
cd pharma-sales-insights
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

1. Download `salesdaily.csv` from the Kaggle dataset *Pharma Sales Data* (Milan Zdravkovic) and place it in `data/raw/`.
2. Create a `.env` file in the project root with your Gemini key and model name (the model id comes from Google AI Studio):
   ```
   GEMINI_API_KEY=your_key_here
   GEMINI_MODEL=your_gemini_model_id
   ```
   Without a key, the app still works through the rule-based fallback.
3. Build the database and outputs by running the scripts in `src/` in numeric order.
4. Start the app:
   ```bash
   streamlit run app/app.py
   ```
5. Optional: refresh the Power BI CSVs with `python src/11_export_powerbi.py`, then open the `.pbix` in `reports/powerbi/`.
6. Run the tests with `pytest`.

## Data attribution

*Pharma Sales Data* by Milan Zdravkovic (Kaggle), licensed [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). This project is for portfolio use and is not for commercial use.

## Author

**Yokesh** (MSc Computer Science)
[GitHub](https://github.com/yokesh-45) | [LinkedIn](https://www.linkedin.com/in/yokesh-s-a3971a293)
**🔗 Live demo:** [pharma-sales-insights.streamlit.app](https://pharma-sales-insights.streamlit.app)