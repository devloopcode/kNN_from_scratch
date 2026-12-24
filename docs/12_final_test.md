# Step 12: Final test

## What we did
Scored the frozen model on the test set, once.

## Why
Cross-validation helped us choose, so its best score can be slightly optimistic. The test set was not used for any choice.

## How
`run_final_test_once` saves the result in `reports/metrics.json`. Later runs only show the saved result. The interval comes from resampling the test rows 1,000 times.

## Results
- **Macro-F1: 0.9309** (95% interval 0.9219 to 0.9399).
- Accuracy: 0.9192.

| Class | Precision | Recall | F1 | Beans |
|---|---|---|---|---|
| BARBUNYA | 0.959 | 0.872 | 0.913 | 265 |
| BOMBAY | 1.000 | 1.000 | 1.000 | 104 |
| CALI | 0.905 | 0.963 | 0.933 | 326 |
| DERMASON | 0.920 | 0.911 | 0.916 | 709 |
| HOROZ | 0.964 | 0.938 | 0.951 | 372 |
| SEKER | 0.932 | 0.941 | 0.936 | 406 |
| SIRA | 0.855 | 0.880 | 0.867 | 527 |

![Confusion matrix](../figures/12_confusion.png)

## What the results mean
The test score is a little below cross-validation (0.9374), which is inside the interval, so there is no sign of a serious problem. The perfect BOMBAY score looked suspicious, so I checked it: in training, the smallest BOMBAY bean has an area of 114,004 and the largest bean of any other class 116,272. Size alone almost separates it. SIRA is the weakest class.

## Interview line
"The model reached 0.931 macro-F1 on a test set I used once, close to my cross-validation estimate."

## Check yourself
1. Why can the cross-validation score be slightly optimistic?
2. Why check a perfect score?
3. What does a recall of 0.872 for BARBUNYA mean?
