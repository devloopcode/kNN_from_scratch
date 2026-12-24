# Step 6: Load the Dry Bean data

## What we did
Downloaded the UCI Dry Bean data (id 602) and read its real shape, types and license.

## Why
Facts about the data must come from the file, not from memory.

## How
`download_raw()` saves `data/raw/dry_bean.csv` once and never overwrites it.

## Results
- 13,611 rows and 17 columns: 16 numeric features and `Class`.
- License on the UCI page: CC BY 4.0, so reuse is allowed with credit.

| Class | Beans |
|---|---|
| DERMASON | 3,546 |
| SIRA | 2,636 |
| SEKER | 2,027 |
| HOROZ | 1,928 |
| CALI | 1,630 |
| BARBUNYA | 1,322 |
| BOMBAY | 522 |

## What the results mean
The largest class has 6.8 times more beans than the smallest. That is why we use macro-F1 and not accuracy alone.

## Interview line
"I verified the size, types, class balance and license from the source before modelling."

## Check yourself
1. How many features are there?
2. Why does class imbalance matter for the metric?
3. What does CC BY 4.0 ask for?
