# Step 7: Clean

## What we did
Looked for data problems and removed 68 exact copies.

## Why
If the same row is in train and test, kNN finds it at distance 0. The score then looks better than it should.

## How
`clean()` returns a new table without copies, and stops if a value is missing. The raw file is unchanged.

## Results
- Missing, infinite, or non-positive values: 0.
- Same measurements with different classes: 0.
- Extra exact copies: 68, all HOROZ.
- Rows: 13,611 before, 13,543 after.

## What the results mean
The data is clean apart from the copies. Two different beans could in theory measure exactly the same, but 68 full matches across 16 features, all in one class, look like repeated records.

## Interview line
"I removed exact duplicates before splitting, because they leak answers and kNN exploits that directly."

## Check yourself
1. Why are duplicates especially dangerous for kNN?
2. Why remove them before the split?
3. Is the raw file changed?
