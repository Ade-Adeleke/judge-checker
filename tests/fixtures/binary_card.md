# Judge card: judge

- Labels: labels.jsonl (annotator: human)
- Verdicts: verdicts.jsonl
- Items: 196 used of 200 labelled (4 excluded: missing human label)
- Intervals: 95% analytic (Wilson; Fleiss-Cohen-Everitt for kappa)

## Agreement with human labels

| Statistic | Estimate | 95% CI | n |
|---|---|---|---|
| Percent agreement (not chance-corrected) | 0.842 | 0.784 to 0.886 | 196 |
| Cohen's kappa | 0.680 | 0.577 to 0.783 | 196 |
| Sensitivity | 0.877 | 0.801 to 0.927 | 106 |
| Specificity | 0.800 | 0.706 to 0.870 | 90 |
| False-pass rate | 0.200 | 0.130 to 0.294 | 90 |
| False-fail rate | 0.123 | 0.073 to 0.199 | 106 |

## Confusion matrix

| | Judge pass | Judge fail |
|---|---|---|
| Human pass | 93 | 13 |
| Human fail | 18 | 72 |

## Warnings

- 4 items with a missing human label were excluded.

## Gates

- PASS cohen_kappa >= 0.6 (observed 0.680)

## Methods

- Percent agreement (not chance-corrected): percent agreement (not chance-corrected); Wilson interval
- Cohen's kappa: Cohen's kappa; Fleiss-Cohen-Everitt (1969) standard error
- Sensitivity: sensitivity P(judge pass \| human pass); Wilson interval
- Specificity: specificity P(judge fail \| human fail); Wilson interval
- False-pass rate: false-pass rate P(judge pass \| human fail); Wilson interval
- False-fail rate: false-fail rate P(judge fail \| human pass); Wilson interval
