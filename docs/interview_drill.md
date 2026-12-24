# Interview drill

## Rewrite from an empty file
Do not look at the code. Then run the tests.

| Exercise | Target | Test |
|---|---|---|
| `euclidean_loops` | 5 min | `pytest tests/test_distances.py -k "loops and not quick"` |
| `euclidean_fast` | 10 min | `pytest tests/test_distances.py -k fast` |
| `find_neighbors` | 15 min | `pytest tests/test_neighbors.py` |
| `KNNClassifier.predict_proba` | 15 min | `pytest tests/test_classifier.py` |

The target times are suggestions.

## Explain in one minute
1. **The project:** "I wrote kNN with NumPy, matched scikit-learn in tests, and classified 7 types of beans. Macro-F1 was 0.931 on a test set I used once."
2. **The algorithm:** store the data, measure distances, keep the k nearest, vote.
3. **The biggest lesson:** scaling. Without it, two area features made up over 99.99% of the squared distance and macro-F1 was 0.713 instead of 0.934.

## Hard questions
- **Why kNN and not logistic regression?** For learning. In cross-validation they were about equal (0.9374 and 0.9365), and logistic regression predicts without searching the training data, so I would consider it first in production.
- **What is the weakest part?** DERMASON and SIRA are confused: 44.6% of the errors.
- **How did you avoid leakage?** Removed duplicates before the split, scaled inside the pipeline, tuned on training folds, and opened the test set once.
- **How would you make it faster?** Compiled code, approximate neighbor search, or fewer training rows and features. Then I would measure again.
- **What happens with many features?** Distances become more alike, so "nearest" means less. This is the curse of dimensionality.
