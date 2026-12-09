# Model metrics (synthetic data)

## Clinic No-Show Prediction  (n=3,000, event rate 18.7%, threshold 0.3)
| Model               |   AUC |   Precision |   Recall |    F1 |
|:--------------------|------:|------------:|---------:|------:|
| Logistic Regression | 0.793 |       0.47  |    0.557 | 0.51  |
| Random Forest       | 0.77  |       0.432 |    0.429 | 0.43  |
| Gradient Boosting   | 0.755 |       0.436 |    0.507 | 0.469 |
Top drivers (Logistic Regression): prior_no_shows (0.107), sms_reminder (0.079), lead_time_days (0.038), insurance_type (0.036)
Default business impact (Logistic Regression): net $4,020/mo; blanket approach $-1,464/mo

## Equipment Failure / Predictive Maintenance  (n=5,000, event rate 8.1%, threshold 0.25)
| Model               |   AUC |   Precision |   Recall |    F1 |
|:--------------------|------:|------------:|---------:|------:|
| Logistic Regression | 0.864 |       0.438 |    0.48  | 0.458 |
| Random Forest       | 0.874 |       0.441 |    0.51  | 0.473 |
| Gradient Boosting   | 0.877 |       0.425 |    0.529 | 0.472 |
Top drivers (Gradient Boosting): days_since_service (0.161), vibration_mm_s (0.074), temperature_c (0.031), runtime_hours (0.014)
Default business impact (Gradient Boosting): net $205,152/mo; blanket approach $-97,344/mo

## Forecast backtest - All locations (3 rolling 90-day folds)
| Model                                |   Fold 1 MAPE % |   Fold 2 MAPE % |   Fold 3 MAPE % |   Avg MAPE % |   Avg WAPE % |
|:-------------------------------------|----------------:|----------------:|----------------:|-------------:|-------------:|
| Gradient Boosting (calendar + trend) |           11.66 |           12.19 |           12.64 |        12.16 |        10.13 |
| Holt-Winters (ETS)                   |           18.68 |           20.84 |           26.27 |        21.93 |        14.55 |
| Seasonal naive (last week)           |           20.75 |           26.5  |           27.71 |        24.99 |        16.61 |

## Forecast backtest - Katy (3 rolling 90-day folds)
| Model                                |   Fold 1 MAPE % |   Fold 2 MAPE % |   Fold 3 MAPE % |   Avg MAPE % |   Avg WAPE % |
|:-------------------------------------|----------------:|----------------:|----------------:|-------------:|-------------:|
| Holt-Winters (ETS)                   |           38.27 |           24.7  |           30.11 |        31.03 |        20.4  |
| Gradient Boosting (calendar + trend) |           40.34 |           28.61 |           37.12 |        35.36 |        28.44 |
| Seasonal naive (last week)           |           38.99 |           41.66 |           36.43 |        39.03 |        30.62 |

## Segmentation
|   k |   inertia |   silhouette |
|----:|----------:|-------------:|
|   2 |   4110.72 |        0.435 |
|   3 |   3122.01 |        0.281 |
|   4 |   2406.1  |        0.335 |
|   5 |   2193.36 |        0.311 |
|   6 |   1995.31 |        0.299 |
|   7 |   1847.17 |        0.264 |
|   8 |   1742.39 |        0.233 |

K=4 silhouette 0.335
| segment           |   clients |   annual_spend |   visits_12m |   days_since_last_visit |   % of clients |   % of revenue |
|:------------------|----------:|---------------:|-------------:|------------------------:|---------------:|---------------:|
| Champions         |       112 |         4530.4 |         20.8 |                    18.7 |           14   |           49.1 |
| Steady Regulars   |       266 |         1273.8 |          8.5 |                    53.2 |           33.2 |           32.8 |
| New & Warming Up  |       202 |          564.2 |          3.9 |                    31.6 |           25.2 |           11   |
| Lapsing / At Risk |       220 |          329.2 |          2.5 |                   370.9 |           27.5 |            7   |
