# Step 10: Baselines and scaling

## What we did
Wrote a small standard scaler and compared four models with 5-fold cross-validation.

## Why
A score means little without something simple to compare it with.

## How
The scaler is inside the `Pipeline`, so in each fold it learns only from the training part.

## Results
| Model | Macro-F1 | Std over folds | Accuracy |
|---|---|---|---|
| Most frequent class | 0.0593 | 0.0000 | 0.2619 |
| kNN (k=5), not scaled | 0.7129 | 0.0061 | 0.7131 |
| kNN (k=5), scaled | 0.9339 | 0.0048 | 0.9209 |
| Logistic regression, scaled | 0.9365 | 0.0037 | 0.9243 |

My scaler gives the same values as scikit-learn's.

## What the results mean
Scaling raises macro-F1 from 0.7129 to 0.9339. Logistic regression is slightly ahead of untuned kNN, but the gap is smaller than the spread between folds.

## Interview line
"Scaling added 0.22 macro-F1. I fit the scaler inside the pipeline to avoid leakage."

## Check yourself
1. Why must the scaler be inside the pipeline?
2. Why is macro-F1 so low for the most frequent class model?
3. Is logistic regression clearly better here?
