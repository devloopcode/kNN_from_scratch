# Interview questions

## Step 0
**What does "from scratch" mean in your project?**
I wrote the distances, neighbor search, voting and weighting with NumPy. I used scikit-learn for the workflow around it, and its kNN only to check mine.

**How can someone reproduce your results?**
Package versions are pinned, the random seed is in one config file, and the setup is a few commands.

## Step 1
**How does kNN make a prediction?**
It computes the distance from the new point to every training point, keeps the k closest, and takes the majority class.

**Why is kNN called lazy, and what does that cost?**
`fit` only stores the data, so training is cheap. Prediction is expensive, because each new point is compared with the training data.

**What can go wrong with a very small k?**
One unusual point can decide the prediction, so the model follows noise: it overfits.

## Step 2
**How do you compute all the distances without loops?**
I expand `|a - b|²` into `|a|² + |b|² - 2(a·b)`. All the dot products then come from one matrix multiplication.

**Why not just use broadcasting?**
It builds an array of shape (n_a, n_b, n_features). For 1,000 x 10,000 points with 16 features, that is 1.28 GB.

**What is the weak point of the fast formula?**
Rounding. A squared distance near 0 can come out negative, so I clip at 0 before the square root.

**Euclidean or Manhattan?**
Euclidean squares the differences, so one large difference counts more. I would choose between them with cross-validation.
