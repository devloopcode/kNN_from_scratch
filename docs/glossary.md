# Glossary

- **kNN (k-Nearest Neighbors):** predicts from the k most similar known examples.
- **Classification:** predicting a category, such as a bean type.
- **Macro-F1:** the F1 score of each class, averaged so every class counts equally.
- **Virtual environment:** a private set of Python packages for one project.
- **Pinned version:** an exact package version, such as `numpy==2.5.5`.
- **Editable install:** installing a project so Python uses its source files directly.
- **Random seed:** a starting number that makes random results repeatable.

## Step 1
- **Feature:** one measured value that describes an example, such as a bean's area.
- **Euclidean distance:** straight-line distance: the square root of the summed squared differences.
- **Neighbor:** a known example close to the new point.
- **Majority vote:** the most common class among the neighbors wins.
- **Lazy learner:** a model that only stores the data in `fit` and does the work in `predict`.
- **Non-parametric:** a model without a fixed number of learned values; kNN keeps the training data.
- **Hyperparameter:** a setting chosen by us, not learned from the data, such as k.

## Step 2
- **Manhattan distance:** the sum of the absolute differences between two points.
- **Broadcasting:** NumPy's way of combining arrays of different shapes without writing loops.
- **Dot product:** multiply matching values of two rows, then add the results.
- **Vectorized code:** code that works on whole arrays at once instead of using Python loops.
- **float64:** a decimal number stored in 8 bytes, with about 16 significant digits.
- **Clipping:** replacing values beyond a limit with that limit, such as negatives with 0.

## Steps 3 to 5
- **`argpartition`:** puts the k smallest values first, without sorting them.
- **Vote share:** the part of the votes a class receives; our predicted probability.
- **Distance weighting:** closer neighbors count more.
- **Regression:** predicting a number instead of a category.
- **Chunk:** a block of rows handled together to limit memory.

## Steps 6 to 14
- **Data leakage:** information that would not be available for new data helps the model, so the score is too good.
- **Stratified split:** a split that keeps the class shares.
- **Standard scaling:** giving each feature mean 0 and standard deviation 1.
- **Pipeline:** preprocessing and model as one object, fitted together.
- **Baseline:** a simple model to compare with.
- **Cross-validation:** train on some folds, score on the remaining one, and rotate.
- **Overfitting:** learning noise in the training data, so new data is predicted worse.
- **Precision:** of the beans predicted as a class, the share that is right.
- **Recall:** of the beans truly in a class, the share that is found.
- **Confusion matrix:** counts of true classes against predicted classes.
- **Bootstrap interval:** a range for a score, from resampling the rows many times.
- **Out-of-fold prediction:** a prediction for a row made by a model that did not train on it.
- **KD-tree:** a structure that can skip far points during the search.
