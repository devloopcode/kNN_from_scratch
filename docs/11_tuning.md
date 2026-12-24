# Step 11: Tuning

## What we did
Tried 40 settings: 10 values of k, 2 weightings and 2 distances.

## Why
These settings are not learned from the data, so we choose them with cross-validation on the training set.

## How
`GridSearchCV` with the same 5 folds as Step 10, scored with macro-F1.

## Results
Best: **k = 21, distance weights, Euclidean**, with macro-F1 0.9374 (std over folds 0.0042).

| k (uniform weights) | Training (1 fold) | Validation (5 folds) |
|---|---|---|
| 1 | 1.0000 | 0.9199 |
| 5 | 0.9532 | 0.9339 |
| 9 | 0.9464 | 0.9367 |
| 21 | 0.9416 | 0.9363 |
| 51 | 0.9353 | 0.9336 |

![Training and validation score by k](../figures/11_k_curve.png)

## What the results mean
k = 1 memorizes: the best training score and the worst validation score. From about k = 7 to 21 the validation curve is almost flat, so k = 21 is a good choice but not a clearly better one. Tuned kNN (0.9374) and logistic regression (0.9365) are about equal.

## Interview line
"I tuned with cross-validation. The curve was flat around the best k, so the model is not sensitive to that choice."

## Check yourself
1. Why not choose k from the training score?
2. What does a flat curve tell us?
3. Why did we not use the test set here?
