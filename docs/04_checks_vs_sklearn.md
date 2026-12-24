# Step 4: Input checks and comparison with scikit-learn

## What we did
Added clear errors for bad input, and compared our classifier with scikit-learn's.

## Why
My own tests can share my own misunderstandings. An independent implementation can expose them.

## How
- `fit` checks shape, numbers, missing values, matching lengths and parameters. `predict` checks that the model is fitted and the columns match.
- The comparison covers several values of k, both weightings and both distances.
- We compare sorted distances, because with ties two libraries can keep different, equally correct rows.

## Results
- On 500 new points, for k = 1, 5, 15 and both distances: 100% identical predictions.
- Largest distance gap: 2.7e-15.
- The tests found a real bug: `predict` before `fit` gave a confusing `AttributeError`. It now gives a clear "not fitted" message.

## What the results mean
The gap is only rounding, so our kNN matches scikit-learn on everything tested. This is strong evidence, not a proof for every possible input.

## Interview line
"I tested my kNN against scikit-learn over many settings, and compared distances because ties make row numbers ambiguous."

## Check yourself
1. Why compare with another implementation?
2. Why can neighbor rows differ while both answers are right?
3. What should happen if X contains a missing value?
