# Expected EMG hold-out score

Weak-shift forest (#61).

| Item | Value |
|---|---|
| Expected score | Macro-F1 of 0.266776 ± 0.010157 (mean ± sample SD across folds) |
| Validation | Five GroupKFold splits by subject, using Ninapro DB1 E1 subjects S1–S22 |
| Calibration and scoring | Fit each subject’s per-channel RMS using their unlabelled repetitions 1–2. Score every window, including calibration windows, to match final submission scoring. |
| Frozen model commit | `ad19fa31d57ea2173a016808ed85e32a13a285a6` |

The separate Calibration score is in [RESULTS.md](RESULTS.md#final-numbers).
