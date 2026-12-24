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

## Steps 3 to 5
**Why `argpartition` and not a full sort?**
I only need the k nearest, so ordering all the other rows is wasted work. I sort the k afterwards.

**How do you break a tied vote?**
The smallest class in sorted order wins, so the result is always the same.

**What happens with distance weights when a distance is 0?**
Only the neighbors at distance 0 vote. Otherwise I would divide by zero.

**How do you control memory?**
I process queries in chunks. In my test, peak memory fell from 482.4 MB to 42.9 MB with the same neighbors.

## Steps 6 to 9
**Why remove duplicates?**
The same row in train and test gives kNN the answer at distance 0.

**Why does scaling matter so much for kNN?**
Distance adds the features together. Here, two area features made up over 99.99% of the squared distance.

## Steps 10 to 14
**Why macro-F1?**
The classes are unbalanced, and macro-F1 counts each class equally. I also report precision and recall per class.

**How did you choose k?**
5-fold cross-validation on the training set. The curve was flat from about 7 to 21, so the exact value mattered little.

**How do you know the final score is honest?**
Every choice used the training set, and the test set was used once: 0.9309, close to 0.9374 in cross-validation.

**When would you not use kNN?**
With a very large training set, strict speed limits, or many uninformative features.
