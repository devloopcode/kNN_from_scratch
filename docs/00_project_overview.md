# Step 0: Project overview

## The goal
Build k-Nearest Neighbors (kNN) from scratch, prove it is correct, then use it on a real problem. I should be able to explain every line and rewrite the core in an interview.

**kNN in one example:** to guess the type of a new bean, find the k most similar beans we already know and let them vote. With k = 3 and neighbors `A, A, B`, the answer is `A`.

## What "from scratch" means here
| I write it myself (NumPy only) | scikit-learn is allowed |
|---|---|
| Distances, neighbor search, voting, probabilities, distance weighting, regressor, chunking | Split, `Pipeline`, `StandardScaler`, cross-validation, metrics, baselines |
| A small standard scaler, for learning | Its own kNN, only as a reference to check mine |

My classes also use scikit-learn's base classes so they work inside `Pipeline`. Those contain no kNN logic.

## The plan
- **Part A, the algorithm (Steps 1-5):** by hand, distances, neighbor search and classifier, input checks and comparison with scikit-learn, then weighting, regressor and memory.
- **Part B, a real problem (Steps 6-14):** load, clean, split, explore, baseline and scaling, tuning, final test, speed, then error analysis, demo and README.

**Dataset for Part B:** UCI "Dry Bean" (id 602). Its size, columns and license will be checked in Part B, not assumed.

**Main metric:** macro-F1. It gives every class the same importance, so a rare class cannot be ignored.

## Interview line
"I wrote kNN with NumPy, tested it against scikit-learn, then used it on a real multi-class problem with a clean workflow."

## Check yourself
1. Which parts do I write myself, and which come from scikit-learn?
2. Why compare my kNN with scikit-learn's?
3. Why is accuracy alone not enough when some classes are rare?
