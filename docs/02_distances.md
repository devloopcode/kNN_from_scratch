# Step 2: Distances

## What we did
Wrote Euclidean distance in three ways (loops, broadcasting, fast formula) and Manhattan distance, with NumPy only.

## Why
kNN needs a number for "similar". The loop version is slow but easy to trust, so it checks the quick ones.

## How
Each function turns A `(n_a, n_features)` and B `(n_b, n_features)` into a table D `(n_a, n_b)`. All inputs become float64 first, because small integer types wrap around when subtracted.

- **Loops:** one pair of rows at a time.
- **Broadcasting:** `A[:, np.newaxis, :] - B` creates every difference at once, in a 3D array.
- **Fast formula:** `|a - b|² = |a|² + |b|² - 2(a·b)`. `A @ B.T` gives all the dot products. Negative squared distances are clipped at 0.
- **Manhattan:** the sum of the absolute differences, added one feature at a time so no 3D array is needed.

## Results
Best of 5 runs, 300 x 1,000 points with 16 features, on my computer:

| Version | Time |
|---|---|
| Loops | 458.54 ms |
| Broadcasting | 4.83 ms |
| Fast formula | 0.42 ms |

- Largest difference between the fast formula and the loops: about 2.2e-15.
- For 1,000 x 10,000 points with 16 features, the 3D array needs 1.28 GB; the 2D result needs 0.08 GB.
- Distance from 300 rows to themselves: 78 squared values were negative before clipping. After clipping, the largest distance was about 1.2e-07 instead of 0.
- From (0, 0): Euclidean says (3, 3) is nearer than (0, 5), at 4.243 against 5. Manhattan says the opposite, 6 against 5.
- `pytest`: 17 passed, 15 of them for distances.

## What the results mean
The fast formula gives the same answers, up to rounding, in much less time. Its weak point is identical points: the distance can be tiny instead of exactly 0. In Step 3 we recompute the k chosen distances directly to fix that. The choice of distance can also change which neighbor is nearest.

Exact times change between runs and computers.

## Interview line
"I expand the squared distance so the work becomes one matrix product, clip negatives caused by rounding, and test it against a simple loop version."

## Check yourself
1. Why does broadcasting need so much memory?
2. Why can a squared distance come out negative in the fast formula?
3. Why convert to float64 before subtracting?
