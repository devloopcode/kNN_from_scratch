# Decision log

| Step | Decision | Why | Rows before | Rows after |
|---|---|---|---|---|
| 0 | Python 3.13.7 | Already installed, and all packages work with it | n/a | n/a |
| 0 | Random seed 42 | Any fixed number works; it must stay the same | n/a | n/a |
| 1 | Toy example where k=1 and k=3 disagree | Shows that the choice of k matters | n/a | n/a |
| 2 | Keep the loop version as a reference | Easy to trust, and it checks the quick versions | n/a | n/a |
| 2 | Clip negative squared distances at 0 | Rounding can make them negative, and the square root would be NaN | n/a | n/a |
| 3 | Vote ties go to the smallest class | Always gives the same answer | n/a | n/a |
| 3 | Recompute the k chosen distances directly | Identical points must be at exactly 0 | n/a | n/a |
| 3-5 | Claude wrote the code instead of practice mode | I asked for all steps at once; I practise with the interview drill | n/a | n/a |
| 5 | Default chunk of 256 queries | 42.9 MB peak in the test, against 482.4 MB all at once | n/a | n/a |
| 5 | Manhattan adds one feature at a time | Avoids a huge 3D array | n/a | n/a |
| 7 | Remove exact copies (I approved it) | Copies could leak between train and test | 13,611 | 13,543 |
| 8 | Stratified split, 20% test | Keeps the class shares; enough rows for each class | 13,543 | 10,834 train + 2,709 test |
| 11 | k=21, distance weights, Euclidean | Best mean macro-F1 in cross-validation, though the lead is tiny | n/a | n/a |
| 12 | Test set used once | Keeps the final score honest | n/a | n/a |
| 14 | Study errors on out-of-fold training predictions | Leaves the test set alone | n/a | n/a |
