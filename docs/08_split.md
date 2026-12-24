# Step 8: Split

## What we did
Kept 20% of the rows as a test set.

## Why
We need beans that no decision has seen, to estimate performance honestly.

## How
`train_test_split` with `stratify` keeps the class shares, and the seed from `config.py` makes it repeatable.

## Results
- Train: 10,834 rows. Test: 2,709 rows.
- Largest class: 26.19% of train and 26.17% of test. Smallest: 3.86% and 3.84%.
- Rows present in both: 0.

## What the results mean
The two parts have almost the same class shares and share no rows. From here, only the training set is used until Step 12.

## Interview line
"I used a stratified split, checked there was no overlap, and left the test set closed until the end."

## Check yourself
1. What does `stratify` do?
2. Why split before exploring the data?
3. How many times may we use the test set?
