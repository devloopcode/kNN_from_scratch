# Decision log

| Step | Decision | Why | Rows before | Rows after |
|---|---|---|---|---|
| 0 | Python 3.13.7 | Already installed, and all packages work with it | n/a | n/a |
| 0 | Random seed 42 | Any fixed number works; it must stay the same | n/a | n/a |
| 1 | Toy example where k=1 and k=3 disagree | Shows that the choice of k matters | n/a | n/a |
| 2 | Keep the loop version as a reference | Easy to trust, and it checks the quick versions | n/a | n/a |
| 2 | Clip negative squared distances at 0 | Rounding can make them negative, and the square root would be NaN | n/a | n/a |
