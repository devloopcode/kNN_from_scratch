# Step 3: Neighbor search and classifier

## What we did
Wrote `find_neighbors` and `KNNClassifier`.

## Why
Distances alone predict nothing. We need the k nearest rows, then a vote.

## How
1. Compute the distance table with the fast formula.
2. `np.argpartition` selects the k smallest, in no particular order.
3. Recompute only those k distances directly, so identical points give exactly 0.
4. Sort the k by distance.
5. Count the votes per class. `np.argmax` picks the first maximum, so a tie goes to the smallest class in sorted order.

String labels become integers with `np.unique(y, return_inverse=True)`, and `predict` turns them back.

## Results
- The Step 1 example gives B, A, A for k = 1, 3, 5, as on paper.
- Largest distance from a row to itself: 1.2e-07 with the fast formula, exactly 0 after recomputing.
- With random labels and k = 1: accuracy 1.0 on the training rows, 0.493 on new rows.

## What the results mean
The classifier matches the hand calculation. The random-label test shows a trap: with k = 1 every training point finds itself, so a perfect training score proves nothing.

## Interview line
"I select the k nearest with argpartition, recompute their exact distances, sort them, then count votes."

## Check yourself
1. Why sort after `argpartition`?
2. Why is the training score perfect when k = 1?
3. Who wins a 2-2 vote between A and B?
