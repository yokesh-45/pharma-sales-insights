import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from dateutil.easter import easter, EASTER_ORTHODOX
from statsmodels.tsa.statespace.sarimax import SARIMAX

from ask_engine import answer as ask_question
from sql_guard import open_sandbox

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "processed" / "sales.duckdb"
K, P, Q = 6, 2, 2   # tuned in Step 9 for N02BE only

DRUG_LABELS = {
    "N02BE": "N02BE (paracetamol type)",
    "M01AB": "M01AB (diclofenac type)",
    "M01AE": "M01AE (ibuprofen type)",
    "N02BA": "N02BA (aspirin type)",
    "N05B": "N05B (anxiolytics)",
    "N05C": "N05C (hypnotics, sedatives)",
    "R03": "R03 (airway disease drugs)",
    "R06": "R06 (antihistamines)",
}

st.set_page_config(page_title="Pharma Sales Insights", layout="wide")


@st.cache_data
def load_data():
    con = duckdb.connect(str(DB), read_only=True)
    sales = con.execute("SELECT * FROM sales_clean ORDER BY date").fetchdf()
    health = con.execute("SELECT * FROM health_index ORDER BY month").fetchdf()
    con.close()
    health["month"] = pd.to_datetime(health["month"])
    anomalies = pd.read_csv(ROOT / "reports" / "anomalies_n02be_v2.csv", parse_dates=["date"])
    return sales, health, anomalies


@st.cache_resource
def get_sandbox():
    return open_sandbox(DB)


# Holiday calendar inferred from N02BE zero-sales days (see Step 10b)
EASTER_DAYS = {pd.Timestamp(easter(y, EASTER_ORTHODOX)) for y in range(2014, 2021)}
FIXED = {(1, 1), (1, 7), (12, 19)}


def make_exog(index):
    doy = np.asarray(index.dayofyear)
    cols = {}
    for i in range(1, K + 1):
        cols[f"sin{i}"] = np.sin(2 * np.pi * i * doy / 365.25)
        cols[f"cos{i}"] = np.cos(2 * np.pi * i * doy / 365.25)
    fixed = np.array([(m, d) in FIXED for m, d in zip(index.month, index.day)])
    easter_flag = np.array([t in EASTER_DAYS for t in index])
    cols["holiday"] = (fixed | easter_flag).astype(float)
    return pd.DataFrame(cols, index=index)


@st.cache_resource(show_spinner="Fitting forecast model for this drug (20-40 seconds the first time)...")
def fit_model(drug):
    sales, _, _ = load_data()
    s = sales.set_index("date")[drug].asfreq("D")

    # Final model on all data
    res = SARIMAX(s, exog=make_exog(s.index), order=(P, 0, Q), trend="c").fit(disp=False)

    # Backtest: hold out the last 60 days
    hold = 60
    train, test = s[:-hold], s[-hold:]
    bt = SARIMAX(train, exog=make_exog(train.index), order=(P, 0, Q), trend="c").fit(disp=False)
    bt_pred = bt.get_forecast(hold, exog=make_exog(test.index)).predicted_mean.clip(lower=0)
    naive = s.shift(364).loc[test.index]

    def wape(y, yhat):
        return float(np.abs(y - yhat).sum() / np.abs(y).sum() * 100)

    return s, res, wape(test, bt_pred), wape(test, naive)


sales, health, anomalies = load_data()

st.title("Pharma Sales Insights")
st.caption("Daily sales of 8 drug categories (ATC groups), 2014-01-02 to 2019-10-08. "
           "Forecasting works for all 8 (backtested per drug). Anomalies and the health index "
           "are built for N02BE only.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["Overview", "Forecast", "Anomalies", "Health Index", "Ask the data"])

# ---------------- Overview ----------------
with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Days of data", f"{len(sales):,}")
    c2.metric("First day", str(sales["date"].min().date()))
    c3.metric("Last day", str(sales["date"].max().date()))

    drug = st.selectbox("Drug category", list(DRUG_LABELS), format_func=DRUG_LABELS.get)
    window = st.slider("Rolling average (days)", 7, 90, 30)
    view = sales.set_index("date")[[drug]].rename(columns={drug: "Daily"})
    view["Rolling average"] = view["Daily"].rolling(window).mean()
    st.line_chart(view)

    st.subheader("Monthly seasonality (1.0 = average month)")
    seas = sales.groupby("Month")[drug].mean()
    st.bar_chart(seas / seas.mean())

# ---------------- Forecast ----------------
with tab2:
    drug_fc = st.selectbox("Drug category to forecast", list(DRUG_LABELS),
                           format_func=DRUG_LABELS.get, key="fc_drug")
    st.subheader(f"{DRUG_LABELS[drug_fc]} forecast")
    horizon = st.slider("Days to forecast", 14, 90, 60)

    s, res, model_wape, naive_wape = fit_model(drug_fc)

    zero_share = (s == 0).mean() * 100
    if zero_share > 20:
        st.warning(f"{zero_share:.0f}% of days for this drug have zero sales. "
                   "A Gaussian SARIMAX model is a poor fit for such sparse counts, "
                   "so treat this forecast as indicative only.")

    future = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    fc = res.get_forecast(horizon, exog=make_exog(future))
    pred = fc.predicted_mean.clip(lower=0)
    ci = fc.conf_int().clip(lower=0)

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.plot(s[-180:], color="grey", label="Actual (last 180 days)")
    ax.plot(pred.index, pred, color="tab:blue", label="Forecast")
    ax.fill_between(ci.index, ci.iloc[:, 0], ci.iloc[:, 1], alpha=0.2, color="tab:blue",
                    label="95% interval")
    ax.legend()
    st.pyplot(fig)

    c1, c2 = st.columns(2)
    c1.metric("Model WAPE (last 60 days held out)", f"{model_wape:.1f}%")
    c2.metric("Seasonal naive WAPE (same weekday last year)", f"{naive_wape:.1f}%")
    if model_wape >= naive_wape:
        st.warning("For this drug the model does not beat the seasonal naive baseline "
                   "on the held-out window. Do not rely on this forecast.")

    st.caption("Model: SARIMAX with yearly Fourier terms and a holiday flag. Parameters were "
               "tuned for N02BE only and reused here without retuning. The holiday calendar "
               "was inferred from N02BE zero-sales days and is unverified for other drugs. "
               "The backtest uses one 60-day window (Aug-Oct 2019), so it is a rough check. "
               "The forecast shows the expected level, not daily spikes.")

# ---------------- Anomalies ----------------
with tab3:
    st.subheader("Flagged days (N02BE)")
    only_both = st.checkbox("Show only days flagged by both methods (higher confidence)")
    show = anomalies[anomalies["iforest"] & anomalies["mad"]] if only_both else anomalies
    show = show.sort_values("residual", key=lambda x: x.abs(), ascending=False)
    st.write(f"{len(show)} days shown")
    st.dataframe(show)
    st.subheader("Flagged days per year")
    st.bar_chart(show["date"].dt.year.value_counts().sort_index())
    st.caption("Flags are residuals from the tuned model. Residual = actual minus expected. "
               "Dec 30, 2016 (161 units) is the strongest outlier. Zero-sales days that match "
               "the inferred holiday calendar are no longer flagged. Some Dec-Jan spikes may "
               "be pre-holiday buying (not verified).")

# ---------------- Health Index ----------------
with tab4:
    st.subheader("Monthly Business Health Index (N02BE)")
    st.line_chart(health.set_index("month")["health_index"])
    latest = health.iloc[-1]
    st.metric("Latest scored month", str(latest["month"].date()),
              f"Index {latest['health_index']} ({latest['status']})")
    st.dataframe(health[["month", "avg_daily", "yoy_growth_pct", "cv",
                         "anomaly_days", "health_index", "status"]].round(2))
    st.caption("Index = 40% year-over-year growth + 30% stability + 30% anomaly rate. "
               "Weights and the 40/70 thresholds are assumptions. Holiday months can score low "
               "because of anomaly flags, and months after the 2017 dip get high growth scores "
               "from a low base.")

# ---------------- Ask the data ----------------
with tab5:
    st.subheader("Ask a question about the data")
    st.caption("Gemini writes a SQL query, a read-only guard checks it, and the result is "
               "explained in plain language. If Gemini is unavailable, keyword rules take over.")
    st.caption("Examples: Which month has the highest average N02BE sales? | "
               "Compare average daily sales of all drugs | How many zero-sales days per year?")

    use_llm = st.checkbox("Use Gemini (untick to test the rule-based fallback)", value=True)
    st.session_state.setdefault("ask_count", 0)
    if use_llm and st.session_state["ask_count"] >= 20:
        st.info("Session limit of 20 Gemini questions reached. Using the rule-based fallback.")
        use_llm = False

    with st.form("ask_form"):
        question = st.text_input("Your question")
        submitted = st.form_submit_button("Ask")

    if submitted:
        cur = get_sandbox().cursor()
        with st.spinner("Working on it..."):
            result = ask_question(question, cur, use_llm=use_llm)
        cur.close()
        if use_llm:
            st.session_state["ask_count"] += 1

        if result.error:
            st.warning(result.error)
        else:
            st.write(result.explanation)
            st.caption(f"SQL written by: {result.sql_source} | "
                       f"Explanation written by: {result.explanation_source}")
            st.dataframe(result.df)
            with st.expander("SQL that was run"):
                st.code(result.sql, language="sql")
        if result.notes:
            with st.expander("What happened behind the scenes"):
                for note in result.notes:
                    st.write("- " + note)

st.divider()
st.caption("Data: 'Pharma Sales Data' by Milan Zdravkovic (Kaggle), licensed CC BY-NC 4.0. "
           "Portfolio project, not for commercial use.")