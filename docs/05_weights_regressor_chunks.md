# Step 5: Distance weights, regressor and chunks

## What we did
Added `weights="distance"`, `KNNRegressor`, and block-by-block prediction.

## Why
Closer neighbors are often more informative, some targets are numbers, and the full distance table can be too large for memory.

## How
- **Weights:** 1 / distance, scaled so the nearest neighbor counts 1. If a neighbor is at distance 0, only the neighbors at distance 0 vote.
- **Regressor:** same neighbors, but a (weighted) mean instead of a vote.
- **Chunks:** queries are handled `chunk_size` at a time.
- **Manhattan** now adds one feature at a time, so it never builds a 3D array.

## Results
- Distances 1, 2, 4 give weights 1, 0.5, 0.25. Distances 0, 0, 2 give 1, 1, 0.
- Regression by hand: 25 uniform and 20 weighted; the code agrees.

Peak memory for 3,000 queries and 5,000 training rows:

| chunk_size | Peak memory |
|---|---|
| 64 | 12.2 MB |
| 256 (default) | 42.9 MB |
| 3,000 (all at once) | 482.4 MB |

## What the results mean
Chunks reduce memory a lot and return exactly the same neighbors.

## Interview line
"Distance weighting needs a rule for distance 0, and chunking bounds memory without changing the result."

## Check yourself
1. What goes wrong with 1 / distance for an identical point?
2. What changes between the classifier and the regressor?
3. Do chunks change the predictions?
