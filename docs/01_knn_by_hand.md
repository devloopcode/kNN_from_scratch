# Step 1: kNN by hand

## What we did
Predicted the class of one new point, (3, 3), from 6 known points: distances, 3 nearest, vote. Then a short notebook checked the result and drew it.

## Why
With 6 points, every number can be checked on paper. This example becomes a test for my own classifier in Step 3.

## How
1. Compute the distance from the new point to every known point. Example for P2 = (3, 1): `sqrt((3-3)² + (1-3)²) = sqrt(4) = 2`.
2. Sort the distances and keep the k smallest.
3. The most common class among those k neighbors wins.

Three ideas:
- **Lazy learner:** `fit` only stores the data. The work happens in `predict`.
- **Non-parametric:** kNN learns no fixed set of numbers, such as the slope of a line. It keeps the training data itself, so the model grows with the data.
- **Hyperparameter:** we choose k; the model does not learn it.

## Results
| Point | Class | Distance |
|---|---|---|
| P1 | A | 2.828 |
| P2 | A | 2.000 |
| P3 | A | 2.236 |
| P4 | B | 1.000 |
| P5 | B | 3.000 |
| P6 | B | 5.000 |

| k | Neighbors | Votes | Prediction |
|---|---|---|---|
| 1 | P4 | B: 1 | B |
| 3 | P4, P2, P3 | A: 2, B: 1 | A |
| 5 | P4, P2, P3, P1, P5 | A: 3, B: 2 | A |

![The new point and its 3 nearest neighbors](../figures/01_knn_by_hand.png)

## What the results mean
The nearest point is B, but the next two are A. So k = 1 predicts B and k = 3 predicts A: the choice of k changed the answer. This does not tell us which k is better. For that we need validation, in Step 11.

## Interview line
"kNN stores the training data, then predicts by finding the k closest points and letting them vote."

## Check yourself
1. Why is kNN called a lazy learner?
2. Why do k = 1 and k = 3 disagree here?
3. Is k learned from the data or chosen by us?
