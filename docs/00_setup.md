# Step 0: Setup

## What we did
Created the folders, a virtual environment, pinned package versions, and installed the project itself.

## Why
- **Virtual environment (`.venv`):** a private set of packages for this project, so other projects cannot break it.
- **Pinned versions (`requirements.txt`):** the same code with other versions can give other results.
- **Editable install (`pip install -e .`):** makes `import knn` work from notebooks, tests and the app. "Editable" means Python reads the files in `src/`, so there is no need to reinstall after a change. In an open notebook, restart the kernel to see changes.

## How
Run from the project folder:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
pytest
```

## Results
| Package | Version |
|---|---|
| Python | 3.13.7 |
| numpy | 2.5.5 |
| pandas | 3.1.2 |
| scikit-learn | 1.10.0 |
| matplotlib | 3.11.2 |
| seaborn | 0.13.2 |
| jupyter | 1.1.1 |
| pyarrow | 26.0.1 |
| ucimlrepo | 0.0.7 |
| joblib | 1.6.0 |
| streamlit | 1.69.0 |
| pytest | 9.2.0 |

`pytest`: 2 passed. `import knn` also worked from outside the project folder.

## What the results mean
The tools are ready and the paths in `config.py` are right. These tests say nothing about kNN yet: no algorithm is written.

## Interview line
"I pin versions and use an isolated environment so anyone can reproduce my results."

## Check yourself
1. What problem does a virtual environment solve?
2. Why pin exact versions?
3. What does `pip install -e .` let us do?
