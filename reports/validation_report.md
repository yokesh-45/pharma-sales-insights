# Data Validation Report

| Check | Result | Detail |
|---|---|---|
| Date continuity | PASS | 2014-01-02 to 2019-10-08; rows=2106, expected=2106, missing days=0 |
| Duplicate dates | PASS | 0 duplicates |
| Year column matches date | PASS |  |
| Month column matches date | PASS |  |
| Weekday column matches date | PASS |  |
| Missing values | PASS | 0 missing in drug columns |
| Negative values | PASS | 0 negative values |
| Sample size | PASS | 2106 daily rows (minimum 730 = 2 years) |

## Per-drug summary

| drug   |   mean |   std |   zero_days_% |   iqr_outliers |
|:-------|-------:|------:|--------------:|---------------:|
| M01AB  |   5.03 |  2.74 |           1.9 |             26 |
| M01AE  |   3.9  |  2.13 |           1.7 |             40 |
| N02BA  |   3.88 |  2.38 |           3.7 |             31 |
| N02BE  |  29.92 | 15.59 |           1.2 |             48 |
| N05B   |   8.85 |  5.61 |           2   |             48 |
| N05C   |   0.59 |  1.09 |          67.9 |            160 |
| R03    |   5.51 |  6.43 |          23   |            124 |
| R06    |   2.9  |  2.42 |          12.2 |             81 |

Note: 'Hour' column dropped (aggregation artifact, not hour of day).