# Controlled-stream illustration of the recovery protocol

This repository contains the simulation behind the illustrative application of the
recovery protocol (Section V-E) in the survey

> L. Seddiki and R. Obermaisser, *Concept-Drift-Aware Anomaly Detection in IoT and IIoT
> Systems: An Evidence-Based Survey, Benchmark Review, and Open Gaps*, University of Siegen.

One script, `ve_simulation.py`, regenerates every number, table row, and figure
coordinate of that subsection.

## What the simulation does

A synthetic stream of 24,000 observations with six features and known drift is scored by
one detector under four update policies that correspond to DAEH Tiers 0 to 3. The
recovery quantities of the paper (degradation, time to recovery, and post-recovery
stability) are then computed for each policy.

| Item | Setting |
| --- | --- |
| Normal data | Gaussian, correlation between features i and j equal to 0.5^\|i-j\| |
| Sudden change | Mean of features 0 to 2 shifts by 2 standard deviations at t = 8,000 |
| Gradual change | Standard deviation of features 3 to 5 grows by a factor of 1.8, mixed in linearly between t = 14,000 and t = 16,000 |
| Anomalies | Probability 3 % per observation, two random features offset by 5 standard deviations |
| Detector | Mahalanobis distance, alarm above the 99.5 % quantile of the chi-squared distribution with 6 degrees of freedom, no labels |
| Static (Tier 0) | Fit on the first 2,000 observations, never updated |
| Scheduled (Tier 1) | Refit on the latest 2,000 observations every 2,000 observations |
| Continuous (Tier 2) | Exponentially weighted mean and covariance, lambda = 0.002 |
| Triggered (Tier 3) | Page-Hinkley test (delta = 0.01, threshold 20) on the alarm indicator, then refit on the next 1,000 observations |
| Metric | F1 over the last W = 1,000 observations, evaluated every 100 observations |
| Protocol | epsilon = 0.08, H_d = 2,000, H_s = 1,000, 30 seeds (0 to 29) |

An oracle detector fitted on 2,000 independent observations of each concept gives the
level of the metric that is attainable under that concept.

## Run it

```bash
pip install -r requirements.txt
python ve_simulation.py
```

The run takes about 30 seconds. Options are listed below.

| Option | Meaning |
| --- | --- |
| `--seeds N` | Number of random seeds (default 30) |
| `--rho R` | Feature correlation parameter (default 0.5) |
| `--no-extras` | Skip the sensitivity table, trigger statistics, and figure data |

For example, `python ve_simulation.py --rho 0.0 --no-extras` repeats the main results
without feature correlation.

## Output

The script prints LaTeX-ready rows and comment lines.

| Output block | Where it is used in the paper |
| --- | --- |
| Oracle levels | Text of Section V-E (0.992 before the change, 0.990 after the sudden change, 0.948 after the gradual change) |
| `tab:case` rows | Main results table (updates, aggregate F1, degradation, time to recovery) |
| `sigma_post` lines | Post-recovery stability quoted in the text |
| Page-Hinkley triggers | Number and timing of triggers of the triggered policy |
| `tab:case-sens` rows | Sensitivity table for the window W and the tolerance epsilon |
| Figure coordinates | Curves of the figure (seed 0, W = 1,000, every 200 observations) |

The file `expected_output.txt` holds the output of a reference run with the default
settings. Compare it with your own run, for example

```bash
python ve_simulation.py > my_output.txt
diff my_output.txt expected_output.txt
```

## Reproducibility

- All settings and seeds are fixed in the script. Streams use seeds 0 to 29, and oracle
  samples use seed 10,000 + 10 x seed + concept.
- The reference output was produced with Python 3.13, numpy 2.5.3, and scipy 1.18.1.
  Other library versions may change the last digit of some values.
- The ranking of the policies by aggregate F1 and by time to recovery after the sudden
  change is the same for correlation parameters 0, 0.3, 0.5, and 0.7.

## Scope

The stream is synthetic. The results illustrate the recovery protocol and do not rank
detectors for any application.

## License

MIT, see `LICENSE`.
