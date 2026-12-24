# Step 13: Speed

## What we did
Measured the time to fit and predict 1,000 beans with a growing training set.

## Why
kNN does its work at prediction time, so speed is its main practical weakness.

## How
Best of 3 runs, k = 5, scaled training data, on my computer.

## Results
| Training rows | Mine | scikit-learn, brute force | scikit-learn, KD-tree |
|---|---|---|---|
| 1,000 | 9.5 ms | 2.8 ms | 3.3 ms |
| 2,500 | 21.9 ms | 4.0 ms | 5.5 ms |
| 5,000 | 45.8 ms | 6.5 ms | 8.3 ms |
| 9,834 | 79.9 ms | 12.6 ms | 14.1 ms |

With all 9,834 rows, my Euclidean takes 76.9 ms and my Manhattan 154.7 ms.

![Benchmark](../figures/13_benchmark.png)

## What the results mean
My version is about 6 times slower than scikit-learn's brute force at the largest size, and its time grows roughly in line with the number of training rows. The KD-tree does not win here; trees usually lose their advantage as the number of features grows. Times change between runs and computers.

## Interview line
"My NumPy version is about 6 times slower than scikit-learn's compiled code, and its cost grows with the training set."

## Check yourself
1. Why is kNN slow at prediction and not at training?
2. Why is Manhattan slower than Euclidean here?
3. Why might a KD-tree not help?
