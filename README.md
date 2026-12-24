# kNN from scratch

k-Nearest Neighbors written with NumPy, tested against scikit-learn, then used to classify 7 types of dry beans.

## Results

| | Macro-F1 | Accuracy |
|---|---|---|
| Final test set, used once (2,709 beans) | **0.931** (95% interval 0.922 to 0.940) | 0.919 |

Cross-validation on the training set (10,834 beans):

| Model | Macro-F1 |
|---|---|
| Most frequent class | 0.059 |
| kNN (k=5), not scaled | 0.713 |
| kNN (k=5), scaled | 0.934 |
| Logistic regression, scaled | 0.937 |
| **kNN, tuned** (k=21, distance weights, Euclidean) | **0.937** |

- **Correct:** predictions matched scikit-learn's kNN on every setting compared.
- **Speed:** about 6 times slower than scikit-learn's brute force with 9,834 training rows.
- **Limits:** tuned kNN is no better than logistic regression here. DERMASON and SIRA cause 44.6% of the errors.

![Confusion matrix](figures/12_confusion.png)

## What is from scratch
Distances, neighbor search, voting, distance weights, regression, chunking and a small scaler use NumPy. scikit-learn provides the base classes, pipeline, cross-validation, metrics and the reference kNN.

## Run it
```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
jupyter lab                          # run notebooks 06 to 14 in order for the data and the model
streamlit run app/streamlit_app.py   # needs the model saved by notebook 11
```

Activate `.venv` before opening Jupyter, or the notebooks may use another Python.

## Folders
- `src/knn/`: the code. `tests/`: the tests.
- `notebooks/`: one per step. `docs/`: one explanation per step, plus a glossary and interview questions.
- `reports/`: final metrics and the decision log. `figures/`: the plots.

## Data
Dry Bean, UCI Machine Learning Repository, [doi.org/10.24432/C50S4B](https://doi.org/10.24432/C50S4B), license CC BY 4.0. Introduced by M. Koklu and I. A. Ozkan, "Multiclass classification of dry beans using computer vision and machine learning techniques", 2020. Change made here: 68 exact copies removed.
