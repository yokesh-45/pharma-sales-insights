import warnings
import duckdb
import numpy as np
import pandas as pd
import optuna
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

DB = "data/processed/sales.duckdb"
HOLDOUT = 60
TUNE_WINDOWS = ["2017-10-08", "2018-10-08"]   # used for tuning
TEST_WINDOW = "2019-10-08"                    # never seen during tuning
N_TRIALS = 15
SEEDS = [1, 2, 3, 4, 5]

con = duckdb.connect(DB, read_only=True)
df = con.execute("SELECT date, N02BE FROM sales_clean ORDER BY date").fetchdf()
con.close()
s = df.set_index("date")["N02BE"].asfreq("D")


def make_exog(index, k, dow):
    doy = np.asarray(index.dayofyear)
    dw = np.asarray(index.dayofweek)
    cols = {}
    for i in range(1, k + 1):
        cols[f"sin{i}"] = np.sin(2 * np.pi * i * doy / 365.25)
        cols[f"cos{i}"] = np.cos(2 * np.pi * i * doy / 365.25)
    if dow == "weekend":
        cols["weekend"] = (dw >= 5).astype(float)
    elif dow == "full":
        for d in range(1, 7):
            cols[f"dow{d}"] = (dw == d).astype(float)
    return pd.DataFrame(cols, index=index)


def wape(y, yhat):
    return float(np.abs(y - yhat).sum() / np.abs(y).sum() * 100)


def eval_window(end, k, p, q, dow):
    test = s[: pd.Timestamp(end)].iloc[-HOLDOUT:]
    train = s[: test.index[0] - pd.Timedelta(days=1)]
    m = SARIMAX(train, exog=make_exog(train.index, k, dow),
                order=(p, 0, q), trend="c").fit(disp=False)
    pred = m.get_forecast(HOLDOUT, exog=make_exog(test.index, k, dow)).predicted_mean
    return wape(test, pred.clip(lower=0))


cache = {}  # same params across seeds are only fitted once


def score(params):
    key = tuple(sorted(params.items()))
    if key not in cache:
        try:
            cache[key] = float(np.mean([eval_window(w, **params) for w in TUNE_WINDOWS]))
        except Exception:
            cache[key] = 200.0  # penalty if the model fails to fit
    return cache[key]


def objective(trial):
    params = dict(
        k=trial.suggest_int("k", 1, 6),
        p=trial.suggest_int("p", 0, 3),
        q=trial.suggest_int("q", 0, 2),
        dow=trial.suggest_categorical("dow", ["none", "weekend", "full"]),
    )
    return score(params)


# 5 independent Optuna runs with different seeds
results = []
for seed in SEEDS:
    print(f"Optuna run with seed {seed} ...")
    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=N_TRIALS)
    results.append({"seed": seed, **study.best_params,
                    "tune_wape": round(study.best_value, 2)})

res = pd.DataFrame(results)
print("\nBest parameters per run:")
print(res.to_string(index=False))
print(f"\nTuning WAPE across runs: mean={res.tune_wape.mean():.2f}, "
      f"std={res.tune_wape.std():.2f}, min={res.tune_wape.min()}, max={res.tune_wape.max()}")
print(f"Distinct best parameter sets: "
      f"{res[['k', 'p', 'q', 'dow']].drop_duplicates().shape[0]} out of {len(SEEDS)} runs")
res.to_csv("reports/optuna_stability.csv", index=False)

# Final test on the untouched 2019 window
best = res.sort_values("tune_wape").iloc[0]
best_params = dict(k=int(best.k), p=int(best.p), q=int(best.q), dow=best.dow)
default_params = dict(k=3, p=1, q=1, dow="weekend")

test = s[: pd.Timestamp(TEST_WINDOW)].iloc[-HOLDOUT:]
sn = s.shift(364).loc[test.index]

print("\nFinal test on 2019 window (not used for tuning), WAPE %:")
print(f"Seasonal naive (364d): {wape(test, sn):.1f}")
print(f"Default Fourier model {default_params}: {eval_window(TEST_WINDOW, **default_params):.1f}")
print(f"Tuned model {best_params}: {eval_window(TEST_WINDOW, **best_params):.1f}")