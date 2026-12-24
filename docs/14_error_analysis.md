# Step 14: Error analysis and demo

## What we did
Studied the errors on out-of-fold training predictions, and built a Streamlit demo.

## Why
Knowing where a model fails is more useful than one average score. Using out-of-fold predictions leaves the test set alone.

## How
- `cross_val_predict` predicts each training bean while it is in the validation fold.
- Demo: `streamlit run app/streamlit_app.py`. It starts from a median bean, not a real training row, so it does not simply find itself at distance 0.

## Results
- 801 errors in 10,834 beans (7.39%).
- DERMASON / SIRA: 44.6% of all errors. BARBUNYA / CALI: 13.4%.

| Largest vote share | Beans | Error rate |
|---|---|---|
| Up to 60% | 675 | 44.74% |
| 60-80% | 1,121 | 26.94% |
| 80-99.9% | 2,663 | 6.46% |
| 100% | 6,375 | 0.39% |

![Most common errors](../figures/14_errors.png)

## What the results mean
Nearly half of the errors are one pair of similar beans. Low vote shares go with many more errors, so uncertain beans could be sent to a person. A next idea is a feature that separates DERMASON from SIRA better, such as color; these 16 features only describe size and shape.

## Interview line
"One class pair caused 45% of the errors, and the vote share was a good warning sign for them."

## Check yourself
1. Why not study the test errors in detail?
2. Which pair is hardest?
3. How could low-confidence predictions be used?
