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
