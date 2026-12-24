# Step 9: Explore the training data

## What we did
Looked at class counts, feature scales, correlations and class overlap, on the training set only.

## Why
The plots tell us what kNN will find hard before we train it.

## How
Four plots, saved in `figures/`.

## Results
- `ConvexArea` and `Area` make up 99.9966% of the average squared distance without scaling.
- 21 of the 120 feature pairs have a correlation above 0.9 in absolute value. `Area` and `ConvexArea`: 0.9999.
- Median area: BOMBAY 171,223.5; the next largest class, CALI, 74,629.5.

![Class counts](../figures/09_class_counts.png)
![Feature scales](../figures/09_feature_scales.png)
![Correlations](../figures/09_correlation.png)
![One panel per class](../figures/09_class_panels.png)

## What the results mean
Scaling is essential: without it, kNN sees almost only the area. BOMBAY stands apart, so it should be easy. SIRA overlaps with its neighbors, so it should be harder. Correlated features make size count several times.

## Interview line
"Exploring the training set showed that two area features would decide almost the whole distance without scaling."

## Check yourself
1. Why does a feature with large numbers dominate?
2. Which class looks easiest, and why?
3. What do strongly correlated features do to a distance?
