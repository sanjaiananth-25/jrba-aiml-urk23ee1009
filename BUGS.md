# Bug Fix Documentation

## Debugging Approach

Initially, I ran the automated tests to identify errors
in the existing ML helper functions. I used sample input
values and compared the actual results with the expected
results. After identifying the cause of each error, I
corrected the code and executed the tests again to verify
the results.

## Bugs Identified and Fixed

| # | Function | What goes wrong | Cause in the code | Fix | How I found it |
|---|---|---|---|---|---|
| 1 | apply_threshold() | Equal threshold values were rejected. | Used > instead of >=. | Changed the comparison operator to >=. | I tested the value 0.5 and observed that it returned 0 instead of 1. |
| 2 | encode_labels() | Capital letters and unwanted spaces caused errors. | Input text was not standardised. | Used strip() and lower(). | I tested different combinations of uppercase letters and spaces and checked the results. |
| 3 | split_and_scale() | Testing data influenced training. | The scaler was fitted on the entire dataset. | Split the dataset before fitting the scaler on training data. | I checked the number of samples used by the scaler. During correction, I also encountered an UnboundLocalError and corrected the execution order. |
| 4 | confusion_counts() | False Positive and False Negative counts were incorrect. | The FP and FN counters were interchanged. | Corrected the respective counters. | I compared the calculated confusion counts with the expected values using sample inputs. |
| 5 | precision_recall() | Division by zero caused an error. | The denominator was not checked before division. | Added conditions to return 0.0 when the denominator is zero. | I tested sample inputs that produced zero denominators and verified the corrected results. |
| 6 | f1() | The F1 score was calculated incorrectly. | Arithmetic mean was used instead of harmonic mean. | Replaced the formula with 2PR/(P+R). | I compared the calculated F1 score with the expected mathematical result. |

## Final Verification

After correcting all six bugs, I executed the automated
tests again using pytest. All 18 test cases passed
successfully. I also verified the results through
GitHub Actions.