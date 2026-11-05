# Lab 4 Validation Report

## Summary

- Status: **PASS**
- Shape: 48,842 rows x 15 columns
- Missing required columns: 0
- Unexpected columns: 0
- Type violations: 0
- Exact duplicate rows observed: 52

## Range checks

- `age`: 0 violations, observed 17 to 90, allowed 17 to 90
- `hours-per-week`: 0 violations, observed 1 to 99, allowed 1 to 99
- `capital-gain`: 0 violations, observed 0 to 99999, allowed 0 to 99999
- `capital-loss`: 0 violations, observed 0 to 4356, allowed 0 to 4356

## Missing values

- `workclass`: 2,799 missing values
- `occupation`: 2,809 missing values
- `native-country`: 857 missing values

OpenML converts the Adult dataset's original `?` markers to missing values. The validation step reports them without changing or removing rows. The fitted categorical pipeline handles both literal `?` values and missing values.

## Row handling

The validation stage did not modify or silently drop any row. Cleaning occurs only after the stratified split. Exact duplicates are removed from the training partition only, while the test partition remains untouched.
