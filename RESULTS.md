# EMG Ninapro results

We use real DB1 recordings, exercise E1. S1–S22 are available for development. S23–S27 are saved for the final test and have not been used.

## What we use now

| Part | Choice |
|---|---|
| Windows | 200 ms long, one prediction every 150 ms |
| Preprocessing | Divide each channel by that person's calibration RMS; no extra smoothing |
| Features | Relative MAV, RMS, waveform length, variance and FFT-based mean frequency: 5 per channel, 50 total |
| Feature selection | Keep all 50 |
| Classifier | Supplied random forest, 200 trees, seed 0, imbalance=`balanced` |
| Channel order | Original order |

The custom evaluator fits RMS per subject using the allowed calibration or training-fold signals, then passes the stored scales to preprocessing. This is a deliberate exception to the usual `clf=` or `select_features()` fitting path because an unseen subject needs their own calibration scale. RMS is never fitted on the pooled cohort.

- **Within-subject:** fit channel RMS on the training repetitions of each fold. Use all ten repetitions across the five folds.
- **New-subject — Calibration:** fit each person's RMS separately using only their unlabelled repetitions 1–2, including for unseen subjects. Train on all windows of training subjects and score repetitions 3–10 of test subjects.
- **New-subject — calibration rule, all windows:** use the same subject-fold models and score every test window, including repetitions 1–2. This matches final-test scoring and includes windows that contributed to estimating the RMS scales.

Calibration is **simulated and prompted**. Repetitions 1–2 are spread throughout DB1 rather than recorded before use. This can use later signals for earlier predictions, so these results do not demonstrate live operation. RMS fitting uses signals and repetition indices, not gesture labels.

Older calibrated runs (#15–34, where applicable) removed repetitions 1–2 from classifier training as well as scoring, and used that fixed pool for within-subject RMS. They remain below as history. No scored test repetition contributed to those RMS scales, but they are not the current training-fold protocol. Do not attribute changes between the old and current runs to imbalance handling alone.

“Within-subject” means testing on different repetitions from the same person. “New-subject” means testing on people excluded from classifier training. With up to 12 subjects we use LOSO. With 22 we use five folds by subject. Within-subject testing uses five repetition folds per person. Each fold fits a fresh feature selector and classifier pipeline on training rows only, including StandardScaler and any resampling used.

These are development results: we have used them to make choices. The final-test subjects stay separate. Changing the people, repetitions or folds also changes the experiment, so compare methods within the same test.

## Linear SVM vs weak-shift forest — plan, 2026-11-30

Marissa's fixed linear SVM gained 0.0097 mean macro-F1 over the forest on S1–S10 under Calibration, but S2 scored lower. Try that one classifier on our current S1–S22 folds. Use `LinearSVC(C=1.0, class_weight="balanced", random_state=0, max_iter=5000)` with fold-fitted `StandardScaler`, the same 50 features and the same training-only shift weights as the forest (#61). Keep RMS, windows and scoring fixed. Change requires at least +0.005 on new-subject all-window macro-F1, at most 0.005 within-subject loss, and no convergence warnings. Report S2 and the bottom five separately. No parameter tuning.

## Linear SVM vs weak-shift forest — results, 2026-11-30

| Evaluation | Forest (#61) | Linear SVM (#64) | Change |
|---|---:|---:|---:|
| Within-subject, training-fold RMS | 0.807 ± 0.047 | 0.744 ± 0.051 | −0.0634 |
| New-subject, Calibration | 0.261 ± 0.044 | 0.252 ± 0.058 | −0.0092 |
| New-subject, calibration rule scored on all windows | 0.262 ± 0.043 | 0.252 ± 0.056 | −0.0096 |

Keep the weak-shift forest. The linear SVM lost ground within-subject for all 22 people. Under Calibration, S2 fell from 0.204 to 0.092 and the bottom-five mean fell from 0.212 to 0.175. The ten-subject gain did not carry over to this comparison.

Scores are mean subject macro-F1 ± SD. The notebook ran 115 SVM fits in 192 seconds with zero convergence warnings. Scored labels, subjects and folds matched the saved forest predictions in all three modes. To reproduce, run the weak-shift forest cell followed by **Linear SVM vs weak-shift forest**. S23–S27 were unused.

## Top-25 selection with rise/fall and weak shifts — plan before scores, 2026-11-21

Run one new setting on S1–S22. Compare the tree-ranked top 25 to the matched 60-feature rise/fall plus weak-shift reference (#62). Fit the selector on original training rows inside each fold, shift the full vectors before selecting columns, and apply the same columns to original test windows. Keep the 0.1 shift-copy weights and all other settings fixed. Use the existing +0.005 all-window gain and maximum 0.005 within-subject loss rule against #62. Report rise/fall retention and Calibration diagnostics. S23–S27 stay reserved.

## Top-25 selection with rise/fall and weak shifts — S1–S22 results, 2026-11-21

Selecting 25 features lowered all-window new-subject mean macro-F1 by 0.0188 and within-subject by 0.0033 versus all 60 features with the same shifts (#62). The top-25 means were 0.805 ± 0.046 within-subject, 0.242 ± 0.043 under new-subject Calibration, and 0.243 ± 0.044 under the calibration rule scored on all new-subject windows.

The selector dropped all rise/fall values in all 115 folds. Each new-subject fold kept all ten relative MAV, all ten RMS and five waveform-length values. The Calibration bottom-five mean fell from 0.213 to 0.198, and onset macro-F1 fell from 0.216 to 0.191. Keep all 50 features for the weak-shift candidate. Completed 115 classifier fits and 115 selector fits on the matched folds and windows. No hold-out subjects were used.

## Rise/fall and weak shifts — plan before scores, 2026-11-21

Use S1–S22. Run weak shifts with 50 features and weak shifts plus the ten rise/fall features. Reuse matched current and rise/fall-only scores (#41 and #59). Give originals weight 1 and each left/right shifted copy weight 0.1, inside training folds only. Keep channels 9–10 fixed and move each ring channel's features together. Keep ordinary RMS, balanced class weights, the 200-tree forest, windows and seed fixed. Use the same +0.005 all-window new-subject rule and maximum 0.005 within-subject loss. Report Calibration and its bottom-five, S2 and onset diagnostics separately. S23–S27 stay reserved.

## Rise/fall and weak shifts — S1–S22 results, 2026-11-21

Both shifted settings passed our practical rule. Weak shifts alone gained +0.0055 on the new-subject calibration rule scored on all windows and lost 0.0021 within-subject. The combination gained +0.0059 and lost 0.0014. Adding rise/fall to weak shifts improved the all-window mean by just 0.0004. Weak shifts alone are the simpler candidate.

Under new-subject Calibration, the bottom-five mean rose from 0.175 to 0.212 with weak shifts alone or 0.213 with the combination. S2 rose from 0.059 to 0.204 or 0.211. Rise/fall alone remains best for onsets (0.221 vs 0.216 for the combination and 0.214 for weak shifts alone). On all-window scoring, only 6 and 8 people improved, respectively. In a sensitivity check, excluding S2 from the average changed the gains to −0.0011 and −0.0009. The primary scores include all 22 people.

Both settings completed 115 fits. Scored labels, subject IDs, folds and row order matched #41; weak-shift within-subject predictions match #55 exactly for S1–S20. Predictions are in `outputs/emg_inspection/rise_fall_weak_shifts_s1_s22_predictions.npz`. No hold-out subjects were used.

## Rise/fall with no class weights — plan before scores, 2026-11-21

Run one new setting on S1–S22: ten rise/fall contrasts plus no class weights. Compare with the same-fold current 50 features (#41), no weights alone (#36), and rise/fall alone (#59). Keep 200 ms windows, the 150 ms step, ordinary personal RMS and the existing forest fixed. Use the same +0.005 all-window new-subject gain and maximum 0.005 within-subject loss rule. Report separate Calibration scores and onset/bottom-five diagnostics. S23–S27 stay reserved.

## Rise/fall with no class weights — S1–S22 results, 2026-11-21

The combination gave mean subject macro-F1 0.809 ± 0.048 within-subject, 0.256 ± 0.065 under new-subject Calibration, and 0.257 ± 0.065 under the calibration rule scored on all new-subject windows. The all-window gain over #41 was +0.0013, compared with +0.0042 for no weights alone (#36) and +0.0035 for rise/fall alone (#59). The within-subject change was −0.0003. The combination misses our target.

Under new-subject Calibration, onset macro-F1 was 0.216, versus 0.209 for the current pipeline, 0.215 for no weights alone and 0.221 for rise/fall alone. The combination's bottom-five mean was 0.173, versus 0.175 for the current pipeline. Keep the current pipeline. Completed 115 fits matched to #41 and #36, plus five replayed subject folds to verify the onset diagnostic. No hold-out subjects were used.

## RMS floor and rise/fall — plan before scores, 2026-11-21

Compare separately on S1–S22 against the current all-50 run (#41). Keep folds, windows, forest, features and calibration protocol fixed except for the change tested. Use a 20% personal median ring RMS floor for channels 1–8, or append ten signed contrasts between the first and second halves of each 200 ms window. Two new settings, 115 fits each. Keep our existing +0.005 all-window gain and maximum 0.005 within-subject loss rule. Report new-subject Calibration separately. Check its bottom-five mean and the first two retained windows per gesture repetition as diagnostics. Keep S23–S27 reserved.

## RMS floor and rise/fall — S1–S22 results, 2026-11-21

Mean subject macro-F1 ± SD. Compare with the current-50 reference (#41).

| Setting | Within-subject | New-subject Calibration | New-subject calibration rule, all windows |
|---|---:|---:|---:|
| Current 50 | 0.809 ± 0.047 | 0.255 ± 0.064 | 0.256 ± 0.064 |
| RMS floor | 0.810 ± 0.047 | 0.235 ± 0.062 | 0.237 ± 0.062 |
| Rise/fall (60 features) | 0.810 ± 0.046 | 0.259 ± 0.064 | 0.260 ± 0.065 |

Keep the current pipeline. The 20% floor lowered the all-window new-subject score by 0.0191. In separate Calibration scoring, the bottom-five mean fell from 0.175 to 0.151, S2 fell from 0.059 to 0.057, and only 3 of 22 subjects improved. Rise/fall gained 0.0035 all-window macro-F1, below our +0.005 cutoff, with within-subject change +0.0008. Under Calibration, rise/fall raised onset macro-F1 from 0.209 to 0.221 and the bottom-five mean from 0.175 to 0.176. Onsets are the first two retained windows of each gesture repetition. This is a diagnostic on the development data.

Two new settings, 230 fits total, with matched folds and scored rows. The all-window and within-subject scores used 60,182 windows. Separate Calibration used 47,810 windows, including 4,224 in the onset diagnostic. S23–S27 were unused.

## Weak shifts — S1–S20 results, 2026-11-21

Weaker weights greatly reduce the within-subject cost, but the overall gain is below our cutoff. Mean subject macro-F1 ± SD:

| Setting | Within: training-fold RMS | New subject: Calibration | New subject: calibration rule, all windows |
|---|---:|---:|---:|
| Baseline | 0.805 ± 0.046 | 0.260 ± 0.069 | 0.260 ± 0.066 |
| Weak shifts: copy weight 0.1 | 0.803 ± 0.045 | 0.263 ± 0.047 | 0.264 ± 0.044 |

All-window new-subject gain is +0.0031, below our fixed +0.005 minimum. Within-subject change is −0.0022, which is within the allowed loss. Keep the current pipeline unchanged. Record this as a useful trade-off.

For comparison, the earlier full shifts on the same twenty people, folds and windows scored 0.768 within-subject, 0.253 new-subject under Calibration, and 0.254 under the calibration rule scored on all windows. The fresh baseline exactly reproduces that earlier reference. Weaker weights recovered most of the within-subject loss and slightly improved the new-subject average. This reduces the harm but does not prove its physical cause.

Under new-subject **Calibration**, S2 improves from 0.060 to 0.202, also the new worst-subject score. Only 6 of 20 people improve in new-subject testing (also six on all-window scoring); 7 of 20 improve within-subject. Mean subject recall for g09 changes from 10.0% to 9.1%, and g12 from 9.1% to 8.7%. The two weak gestures remain difficult.

All 210 fits completed on matching folds and windows: 42,992 scored Calibration windows; 54,130 within-subject and all-window windows. All-window scoring includes calibration windows and is not pure Calibration. Calibration is simulated and offline. Every mean, SD and range was recomputed from saved predictions; training-only row counts, weights, 50 features, fixed channels 9–10 and split separation were checked. Within-subject S1–S10 predictions exactly match the earlier weak-shift run. Recorded with scikit-learn 1.9.1, where sample weights also affect bootstrap sampling.

S23–S27 were unused. The chosen 22-subject pipeline and its estimate stay unchanged. The notebook recreates both comparisons without reading result files. Outputs are `weak_shifts_s1_s20_results.json`, `weak_shifts_s1_s20_predictions.npz`, and `weak_shifts_s1_s20_scores.png`.

## Weak shifts — S1–S20 check planned before scores, 2026-11-21

The weak shifts passed the fixed rule on S1–S10. Check the same copy weight 0.1 on S1–S20 against a fresh baseline, without correlations or other changes. Use five subject folds and five repetition folds per person, 105 fits per setting. Keep the original +0.005 all-window new-subject gain / maximum 0.005 within-subject loss rule, RMS calibration, all 50 features, windows and forest fixed. This checks whether the promising result repeats on the larger development pool; it is not an independent final test. S23–S27 stay unused.

## Correlations and weaker shifts — S1–S10 results, 2026-11-21

| Setting | Within: training-fold RMS | New subject: Calibration | New subject: calibration rule, all windows |
|---|---:|---:|---:|
| Baseline | 0.812 ± 0.043 | 0.196 ± 0.062 | 0.197 ± 0.059 |
| Correlations: 58 features | 0.813 ± 0.043 | 0.195 ± 0.068 | 0.194 ± 0.065 |
| Weak shifts: weight 0.1 | 0.811 ± 0.041 | 0.211 ± 0.046 | 0.210 ± 0.043 |

Mean subject macro-F1 ± SD across ten people. Weak shifts pass the rule: all-window new-subject gain +0.0138, within-subject change −0.0014. The earlier full-shift run on these same subjects/folds had within-subject 0.780 and all-window new-subject 0.211. Weaker weights retain most of the gain with much less within-subject loss. Check on twenty subjects before recommending this candidate. The chosen pipeline stays unchanged for now.

Correlations do not help: all-window change −0.0022; within +0.0002. Under new-subject Calibration, S2 is 0.086 at baseline, 0.074 with correlations and 0.150 with weak shifts. Weak shifts change mean subject recall from 3.9% to 2.5% for g09, and from 5.4% to 7.4% for g12. These gestures remain difficult.

All 180 fits completed on matching windows/folds: 21,802 scored Calibration windows; 27,575 within-subject and all-window windows. All-window scoring includes calibration windows and is not pure Calibration. Calibration is simulated and offline. Fresh baseline predictions exactly match the earlier S1–S10 run. S23–S27 were unused. The notebook recreates the comparison; `correlation_weak_shifts_*` files are outputs only.

The earlier full-shift run on twenty subjects showed a trade-off across people: under new-subject Calibration, S2 gained 0.203 macro-F1, while S20 lost 0.072 and S1 lost 0.063. Within-subject scores fell for all twenty people. These observations motivated smaller copy weights; they do not prove the physical cause of the errors.

The new correlation checks matched NumPy Pearson correlations, handled constant channels, checked the ch8/ch1 pair and gain invariance, and confirmed that the original 50 features stay unchanged. A mock forest fit verified copy weights, labels and unchanged test/source arrays. Every reported mean, SD and range was recomputed from saved predictions. Recorded with scikit-learn 1.9.1, where sample weights also affect bootstrap sampling.

## Correlations and weaker shifts — plan before scores, 2026-11-21

Compare exactly three settings on S1–S10: the current 50-feature baseline, add eight adjacent ring-channel Pearson correlations (58 features), and weak shifted copies (50 features, weight 1 for originals and 0.1 for each left/right copy). Keep the two changes separate. Constant channels give correlation zero. No test-subject label or fitted target alignment is used.

The strong shifts may remove useful channel-position detail, but the score changes do not prove that mechanism. Reducing copy weights is a test of that idea. All shifted copies remain in training; their smaller weights reduce their influence. Keep channels 9–10 and test windows unchanged; add copies inside training folds only, after RMS and feature extraction.

Keep 200 ms windows, 150 ms step, RMS, relative MAV, no smoothing/selection, balanced 200-tree forest and seed 0 fixed. Use ten subject folds and five repetition folds per person. New-subject RMS uses unlabelled repetitions 1–2 per person; score Calibration and all windows separately. Within-subject RMS uses training repetitions only. Calibration is simulated and offline. S23–S27 stay unused. Keep the +0.005 all-window gain / maximum 0.005 within-subject loss rule. A useful ten-subject candidate needs a larger check before adoption. Report all three settings, S2 and g09/g12. This is exploratory follow-up to previously inspected development data.

## Shifted training copies — results on S1–S20, 2026-11-20

Keep the current pipeline. Shifted training copies lower both averages on these 20 subjects. Mean subject macro-F1 ± SD:

| Setting | Within: training-fold RMS | New subject: Calibration | New subject: calibration rule, all windows |
|---|---:|---:|---:|
| Baseline | 0.805 ± 0.046 | 0.260 ± 0.069 | 0.260 ± 0.066 |
| Shifted training copies | 0.768 ± 0.051 | 0.253 ± 0.037 | 0.254 ± 0.036 |

All-window new-subject change: −0.0060. Within-subject change: −0.0374. This fails both parts of our rule. The ten-subject new-subject gain did not repeat. The pool and subject folds changed; compare the two paired settings here rather than treating the earlier ten-subject score as the baseline.

Under new-subject **Calibration**, S2 improves from 0.060 to 0.263 and the worst-subject score rises from 0.060 to 0.205. Only 6 of 20 people improve in new-subject testing (also six on all-window scoring); within-subject scores fall for all 20. Mean subject recall for g09 falls from 10.0% to 8.1%; g12 rises from 9.1% to 12.2%. This helps some difficult subjects but loses too much elsewhere.

Both settings completed 105 fits: five subject folds (16 training people, four test people) and 100 within-subject folds, 210 comparison fits total. Calibration scoring uses 42,992 windows; within-subject and all-window scoring use 54,130. The all-window score includes calibration windows and is not pure Calibration. Calibration is simulated and offline. New-subject scales use each person's unlabelled repetitions 1–2; within-subject scales use training repetitions only. S23–S27 were unused, and the chosen 22-subject pipeline stays unchanged.

Checks verified the same scored windows and folds for both settings, correct training-only copy counts, and fixed channels 9–10. Every mean, SD and range was recomputed from saved predictions. Within-subject S1–S10 predictions exactly match the earlier run for both settings. The notebook recreates this experiment without reading result files. Outputs: `shift_training_s1_s20_results.json`, `shift_training_s1_s20_predictions.npz`, `shift_training_s1_s20_scores.png`.

### CPU speed check

Two extra timing fits used the same real baseline fold: 43,267 training windows and 10,863 test windows, fixed 200-tree forest and seed 0. With `n_jobs=1`, fitting took 47.82 seconds; with `n_jobs=-1`, 8.63 seconds: **5.54× faster in this timing pair**, with identical predictions. Prediction took 0.328 versus 0.126 seconds. Timing excludes feature extraction and is not a guaranteed speed-up for every run. The full baseline comparison took 152 seconds and shifted copies 378 seconds, both using all cores.

## Shifted training copies — S1–S20 follow-up plan, 2026-11-20

Repeat the same two settings on S1–S20 as requested. Use five subject folds (16 training subjects, four test subjects) and five repetition folds per person: 105 fits per setting, 210 total. Keep the original and left/right shifted copies inside training folds only, with channels 9–10 fixed. All other settings and the +0.005 all-window gain / maximum 0.005 within-subject loss rule stay fixed. Compare these two fresh runs; the earlier ten-subject results use a different pool and folds. The current 22-subject pipeline stays unchanged during the test. S21–S22 are outside this comparison; S23–S27 remain unused.

Time one identical baseline fold with `n_jobs=1` and `n_jobs=-1` as a separate speed check (two extra fits, fixed model and data). Verify identical predictions. Report fit and prediction times separately; this excludes feature extraction and is one timing pair.

## Shifted training copies — results on S1–S10, 2026-11-20

It helped new subjects, but hurt within-subject performance. Mean subject macro-F1 ± SD:

| Setting | Within: training-fold RMS | New subject: Calibration | New subject: calibration rule, all windows |
|---|---:|---:|---:|
| Baseline | 0.812 ± 0.043 | 0.196 ± 0.062 | 0.197 ± 0.059 |
| Shifted training copies | 0.780 ± 0.046 | 0.209 ± 0.037 | 0.211 ± 0.036 |

The all-window new-subject gain was +0.0141; within-subject fell by 0.0325. This fails our rule allowing at most a 0.005 within-subject loss. Keep the current 22-subject pipeline unchanged. The ten-subject result is a useful trade-off, not a replacement for the current estimate.

Under new-subject **Calibration**, S2 improved from 0.086 to 0.203. The worst-subject score rose from 0.086 to 0.157, and 6 of 10 subjects improved. Five improved on all-window scoring. Within-subject scores fell for all ten people. Mean subject recall for g09 fell from 3.9% to 1.6%; g12 rose from 5.4% to 9.3%. The shifts do not solve both weak gestures or prove electrode position caused the errors.

Both settings completed 60 fits: ten subject folds and fifty within-subject repetition folds, 120 fits total. Same folds and scored windows: 21,802 for Calibration, 27,575 for within-subject and all-window scoring. All-window scoring includes calibration windows and is not pure Calibration. New-subject RMS used unlabelled repetitions 1–2 for every person; within-subject RMS used training repetitions only. S23–S27 were unused.

Checks verified that only training rows expanded, labels stayed with their copies, each channel's five features moved together, channels 9–10 stayed fixed, and original/test arrays stayed unchanged. Shifted feature blocks matched extraction from permuted, already-scaled signals. All 32 existing EMG tests passed. Every reported mean, SD and range was recomputed from saved predictions.

The notebook contains the training cells, plot, checks and conclusion. It needs no result file as an input. Saved outputs: `shift_training_results.json`, `shift_training_predictions.npz`, `shift_training_scores.png` in `outputs/emg_inspection/`.

## Shifted training copies — plan before scores, 2026-11-20

Compare the current pipeline with two extra copies of every training window on S1–S10. Shift ring channels 1–8 one place left/right, moving each channel's five features together. Leave channels 9–10 fixed. Add copies inside each training fold, after RMS scaling and feature extraction, before the model scaler. Test windows stay unchanged.

Keep 200 ms windows, 150 ms step, all 50 features, relative MAV, no smoothing or selection, balanced weights, 200 trees and seed 0. Use ten subject folds and five repetition folds per person. New-subject RMS uses unlabelled repetitions 1–2 for training and test people. Within-subject RMS uses training repetitions only. Report Calibration and the calibration rule scored on all windows separately. Calibration is simulated and offline; S23–S27 stay unused.

A useful result needs at least +0.005 all-window new-subject mean macro-F1 and within-subject loss no greater than 0.005. A passing result needs a 22-subject check before adoption. The notebook trains both settings from the recordings; saved results are outputs only. This tests tolerance to a simple circular shift, not every anatomical or electrode difference between people.

## Current window-size comparison — plan before scores, 2026-11-20

Inspect the original envelope and trailing RMS at 100, 200 and 300 ms. Plots use S1–S3 calibration repetition 1, g09/g11/g12, channel 4; a second figure shows all ten channels for S2/g09. Each panel uses its own amplitude scale. No padding, future samples or hold-out subjects are used.

Compare exactly those three lengths on S1–S10 first, keeping the current RMS normalisation, relative MAV, all 50 features, no selector/smoothing, balanced 200-tree forest and seed 0. Use the same 300 ms source windows and endings for every length; fit the same scales from those common windows. Within-subject scaling still uses training repetitions only. Keep the step at 150 ms, so 100 ms windows have 50 ms gaps.

Rerun 200 ms as the reference. The shared windows and calibration weighting differ from earlier runs, so old baseline numbers are not the reference for this experiment. Report Calibration and all-window new-subject scores separately. A useful candidate needs at least +0.005 all-window mean macro-F1, with within-subject loss no more than 0.005. Keep the current pipeline until this run is assessed. These are exploratory ten-subject results, not a new 22-subject estimate.

RMS plots: `rms_window_sizes_s2_all_channels.png` and `rms_window_sizes_subjects_gestures.png`. Classification comparison completed; see the results below. S23–S27 stay closed.

## Window-size results — S1–S10, 2026-11-20

Mean macro-F1 ± SD across ten subjects. All three settings used the same 26,800 window endings and folds.

| Window | Within-subject: training-fold RMS | New-subject: Calibration | New-subject: calibration rule, all windows |
|---|---:|---:|---:|
| 100 ms | 0.796 ± 0.040 | 0.191 ± 0.060 | 0.191 ± 0.057 |
| 200 ms | 0.814 ± 0.041 | 0.195 ± 0.072 | 0.194 ± 0.067 |
| 300 ms | 0.827 ± 0.039 | 0.195 ± 0.066 | 0.196 ± 0.063 |

Keep **200 ms**. At 100 ms, all-window new-subject mean fell by 0.0032 and within-subject fell by 0.0179. At 300 ms, within-subject rose by 0.0135, but the all-window new-subject gain was only 0.0019, below our 0.005 cutoff. No change to the current final pipeline or EXPECTED_SCORE.md.

The RMS plots show lower, wider responses to some short peaks at 300 ms. The 100 ms curves preserve more detail, but that did not improve classification here. This does not prove the peaks are noise. Window length changes all five feature families, not just RMS. At the fixed 150 ms step, 100 ms windows also leave 50 ms gaps.

Plot examples use calibration repetition 1 only. Their original envelope values are shown in grey, with trailing RMS in blue/orange/green. Each panel has its own amplitude scale. The 100/200/300 ms curves use no future samples and no zero padding. The separate calibration RMS scaling is fixed across the three settings.

Completed 180 fits on real S1–S10, E1. Selectors, model scaling and the classifier use training folds only. Within-subject RMS uses training repetitions; new-subject RMS uses repetition-1–2 signals without labels. All-window scoring includes calibration windows and is not pure Calibration. S23–S27 were unused. Scores and prediction arrays are saved beside the figures. These are ten-subject exploratory results, not a replacement for the current 22-subject estimate.

## Latest comparison: selecting 25 features — 2026-11-20

Both selectors kept exactly 25 features in every fold. Mean macro-F1 ± SD across 22 subjects:

| Selection | Within-subject: training-fold RMS | New-subject: Calibration | New-subject: calibration rule, all windows |
|---|---:|---:|---:|
| All 50 | 0.809 ± 0.047 | 0.255 ± 0.064 | 0.256 ± 0.064 |
| Tree: top 25 | 0.809 ± 0.046 | 0.241 ± 0.063 | 0.243 ± 0.064 |
| L1: top 25 | 0.809 ± 0.046 | 0.242 ± 0.061 | 0.242 ± 0.061 |

Keep **all 50**. Tree lowered the all-window new-subject mean by 0.0136; L1 lowered it by 0.0137. Within-subject changed by less than 0.001 for either method. Neither met the improvement rule.

The old L1 test kept all 50. This test really removed half the features, so the conclusion is stronger: these two 25-feature rankings hurt new-subject performance. This does not rule out every possible subset.

Tree kept all relative-MAV and RMS values, plus five waveform-length values. It dropped all variance and MNF values. L1 selected a different, less consistent set across folds. The stability plot shows those choices; it does not prove which removed feature caused the loss.

Completed 345 classifier fits: five subject folds and 110 within-subject folds per setting. Every setting used the same folds and scored windows. The fresh all-50 predictions exactly match the previous baseline. Calibration scoring uses 47,810 windows; within-subject and all-window scoring use 60,182. All-window scoring includes calibration windows and is not pure Calibration. No S23–S27 data was used.

The notebook trains, plots and saves this comparison itself. An earlier attempt was interrupted; the completed run saves each setting as it finishes. Window length remains a later task.

Before running, we fixed the three settings and the rule: gain at least 0.005 all-window new-subject mean macro-F1, with within-subject loss no greater than 0.005. L1 uses C=0.1 with a top-25 ranking cap; this is different from keeping every nonzero L1 coefficient. Selectors fit inside training folds. All 50 features are calculated before selecting columns.

For later: compare 200 versus 300 ms with the current RMS pipeline; not run here.

## Earlier comparison: 50 versus 52 features

Added the strongest ring-channel share and the sum of squared ring shares. Both use only channels 1–8 after RMS scaling. The original 50 features stay unchanged, including channels 9–10. The extra summaries describe concentration without depending on channel order. The full classifier still uses channel identity through its original features.

Compared exactly these two versions on 2026-11-20. Kept normalisation, features already selected, 200 ms windows, 150 ms step, no smoothing, no selector, original channel order, balanced weights, 200 trees and seed 0 fixed. Before running, the choice rule was an all-window new-subject gain of at least 0.005, with a within-subject loss no greater than 0.005. S2 and weak-gesture recall were checks, not separate selection rules.

| Features | Within-subject: training-fold RMS | New-subject: Calibration | New-subject: calibration rule, all windows |
|---|---:|---:|---:|
| 50 | 0.809 ± 0.047 | 0.255 ± 0.064 | 0.256 ± 0.064 |
| 52 | 0.809 ± 0.047 | 0.254 ± 0.065 | 0.255 ± 0.065 |

Mean ± SD is across 22 subjects. Within-subject and all-window new-subject scoring use 60,182 windows. Calibration scoring uses 47,810 windows, with repetitions 1–2 excluded from that score. All-window scoring includes those calibration windows and matches the final test; it is not pure Calibration.

Keep **50 features**. The summaries did not meet the improvement rule.

All-window new-subject mean change: **-0.0010**; 9 people higher, 13 lower. Within-subject change: **-0.0005**. Separate Calibration mean change: **-0.0011**.

| Check: new-subject Calibration | 50 features | 52 features |
|---|---:|---:|
| S2 macro-F1 | 0.059 | 0.060 |
| g09 recall, mean across subjects | 0.097 | 0.097 |
| g12 recall, mean across subjects | 0.082 | 0.081 |

Both settings completed 115 fits. The original run also checked the training inputs and reproduced #35's baseline predictions exactly. These summaries need no gesture labels. The labelled alignment idea was not run. No hold-out data was used.

To reproduce this comparison, use the notebook cells. They train the models, print the scores and weak-gesture checks, draw both figures, and save JSON results plus compressed prediction arrays. No temporary scripts or precomputed results are inputs. A fresh IPython replay trained both versions from the notebook cells and reproduced every prediction. All 85 code cells also passed a syntax check.

## Earlier comparison: four imbalance options

The new options are `balanced_subsample` (weights recalculated per tree) and `resample` (duplicate examples from smaller classes during training). The earlier two-option result did not rule these out. Some within-subject folds have more uneven counts than the overall dataset.

The four options were compared under the same updated protocol. Keep RMS, relative MAV, current MNF, all 50 features, 200 ms windows, 150 ms step, original channel order, no extra smoothing, 200 trees and seed 0 fixed. Keep balanced unless another option gains at least 0.005 mean Calibration macro-F1 and loses no more than 0.005 within-subject. This is a practical rule, not a significance test. All-window scores are reported separately for the final-test estimate.

Completed on 2026-11-20: all 460 fits, with matching folds, scored windows and training features before imbalance handling.

| Method | Within-subject: training-fold RMS | New-subject: Calibration | New-subject: calibration rule, all windows |
|---|---:|---:|---:|
| Balanced weights | 0.809 ± 0.047 | 0.255 ± 0.064 | 0.256 ± 0.064 |
| No weights | 0.809 ± 0.047 | 0.260 ± 0.065 | 0.260 ± 0.065 |
| Weights per tree | 0.809 ± 0.046 | 0.254 ± 0.064 | 0.256 ± 0.064 |
| Duplicate smaller classes | 0.809 ± 0.046 | 0.256 ± 0.063 | 0.256 ± 0.064 |

Mean ± SD is across 22 subjects. Within-subject and all-window new-subject scores use 60,182 windows; Calibration scores use 47,810, excluding 12,372 calibration windows.

Keep **balanced weights**. None of the other options met the improvement rule. No weights had the highest Calibration mean, but its unrounded gain was 0.0042, below the declared 0.005 cutoff.

- No weights: Calibration mean change +0.0042; 15 subjects higher, 7 lower. Within-subject change -0.0000.
- Weights per tree: Calibration mean change -0.0016; 10 subjects higher, 12 lower. Within-subject change +0.0001.
- Duplicate smaller classes: Calibration mean change +0.0010; 12 subjects higher, 10 lower. Within-subject change -0.0004.

These are offline, simulated-calibration development scores. All-window scoring includes calibration windows and matches the final test. The calibration-only column is a separate number. The old #33–34 scores used fewer classifier-training windows and a different within-subject RMS fit, so do not use them to measure the effect of the new imbalance options.

## Experiment log

Scores are mean macro-F1 across people, with SD and range. Changes use the unrounded scores, so they may differ from subtracting the rounded means.

Compare each proposed change with the current best pipeline on the same data, folds and scoring windows. Keep rejected trials in the log. In the decision column, ‘kept’ means the change carried forward. Reference runs and repeats use ‘n/a’. Some older tests include extra comparisons to show the effect of changing one setting.

The code-version column records the base commit where the notebook edits were uncommitted. When one commit covers several runs, name the notebook cell or configuration for each row.

| # | Date | What changed | Scores | Compared with the reference | Better than previous? | What we chose | Code version |
|---|---|---|---|---|---|---|---|
| 1 | 2026-10-04 | Run the supplied baseline on real S1–S5, E1. The synthetic smoke test also passed. | Within-subject: mean 0.790 (SD 0.054, range 0.743–0.880). New-subject — No calibration: mean 0.161 (SD 0.043, range 0.097–0.210). Across 5 subjects. | Starting result. | n/a | Original baseline. | Base `d910d38`; changes uncommitted |
| 2 | 2026-10-15 | Repeat the S1–S5 baseline before testing smoothing. | Within-subject (repetition split): mean 0.788 (SD 0.054, range 0.741–0.881); New-subject — No calibration (subject split): mean 0.159 (SD 0.045, range 0.092–0.216). Across 5 subjects. | Reference for #3–4. | n/a | Keep the unsmoothed signal. | Base `d5159c4`; changes uncommitted |
| 3 | 2026-10-15 | Average the current and past samples: 3 samples, or 30 ms. | Within-subject (repetition split): mean 0.785 (SD 0.050, range 0.746–0.873); New-subject — No calibration (subject split): mean 0.160 (SD 0.042, range 0.097–0.210). Across 5 subjects. | Vs #2: within −0.003; new +0.001. | no | not kept: no useful gain. | Base `d5159c4`; changes uncommitted |
| 4 | 2026-10-15 | Use the same past-only average with 5 samples, or 50 ms. | Within-subject (repetition split): mean 0.782 (SD 0.050, range 0.743–0.869); New-subject — No calibration (subject split): mean 0.163 (SD 0.047, range 0.092–0.217). Across 5 subjects. | Vs #2: within −0.006; new +0.004. | no | not kept: small new-subject gain with a larger within-subject loss. | Base `d5159c4`; changes uncommitted |
| 5 | 2026-10-15 | Repeat the baseline before switching to adapter.denoise(). | Within-subject (repetition split): mean 0.788 (SD 0.054, range 0.741–0.881); New-subject — No calibration (subject split): mean 0.159 (SD 0.045, range 0.092–0.216). Across 5 subjects. | Matches #2; reference for #6–7. | n/a | Keep the unsmoothed signal. | Base `0dd3e88`; changes uncommitted |
| 6 | 2026-10-15 | Use adapter.denoise(): moving average, win=3, centred with zero padding. | Within-subject (repetition split): mean 0.788 (SD 0.052, range 0.743–0.877); New-subject — No calibration (subject split): mean 0.157 (SD 0.044, range 0.095–0.210). Across 5 subjects. | Vs #5: within +0.000; new −0.002. | no | not kept: new-subject score fell. | Base `0dd3e88`; changes uncommitted |
| 7 | 2026-10-15 | Use adapter.denoise(): moving average, win=5, centred with zero padding. | Within-subject (repetition split): mean 0.785 (SD 0.051, range 0.742–0.872); New-subject — No calibration (subject split): mean 0.156 (SD 0.047, range 0.090–0.210). Across 5 subjects. | Vs #5: within −0.002; new −0.003. | no | not kept: both scores fell. | Base `0dd3e88`; changes uncommitted |
| 8 | 2026-11-04 | Run the baseline on S1–S22, E1. | Within-subject (repetition split): mean 0.795 (SD 0.051, range 0.697–0.881); New-subject — No calibration (5-fold subject GroupKFold): mean 0.176 (SD 0.055, range 0.075–0.266). Across 22 subjects. | Reference for #9–10; different subjects from #1–7. | n/a | Keep the unsmoothed signal. | Base `3456d56`; changes uncommitted |
| 9 | 2026-11-04 | Try the built-in 5-sample moving average on S1–S22. | Within-subject (repetition split): mean 0.790 (SD 0.049, range 0.695–0.872); New-subject — No calibration (5-fold subject GroupKFold): mean 0.173 (SD 0.051, range 0.079–0.259). Across 22 subjects. | Vs #8: within −0.004; new −0.003. | no | not kept: both scores fell. | Base `3456d56`; changes uncommitted |
| 10 | 2026-11-04 | Try Savitzky–Golay smoothing: win=5, order=2, on S1–S22. | Within-subject (repetition split): mean 0.792 (SD 0.051, range 0.694–0.880); New-subject — No calibration (5-fold subject GroupKFold): mean 0.179 (SD 0.053, range 0.076–0.266). Across 22 subjects. | Vs #8: within −0.002; new +0.003. | no | not kept: small new-subject gain with a within-subject loss. | Base `3456d56`; changes uncommitted |
| 11 | 2026-11-04 | Try 100 ms windows; use the same window endings as #12–13. | Within-subject (repetition split): mean 0.775 (SD 0.052, range 0.680–0.866); New-subject — No calibration (5-fold subject GroupKFold): mean 0.181 (SD 0.054, range 0.057–0.261). Across 22 subjects, 58,446 shared windows. | Vs #12: within −0.022; new −0.004. | no | not kept: both scores fell. | Base `3456d56`; changes uncommitted |
| 12 | 2026-11-04 | Use 200 ms windows on the same recordings and endings as #11 and #13. | Within-subject (repetition split): mean 0.798 (SD 0.049, range 0.706–0.881); New-subject — No calibration (5-fold subject GroupKFold): mean 0.184 (SD 0.053, range 0.069–0.262). Across 22 subjects, 58,446 shared windows. | Reference for the window test. | n/a | Reference. 200 ms remained the default. | Base `3456d56`; changes uncommitted |
| 13 | 2026-11-04 | Try 300 ms windows on those same endings. | Within-subject (repetition split): mean 0.810 (SD 0.047, range 0.710–0.895); New-subject — No calibration (5-fold subject GroupKFold): mean 0.188 (SD 0.060, range 0.057–0.273). Across 22 subjects, 58,446 shared windows. | Vs #12: within +0.013; new +0.003. | no | not kept: small new-subject gain and gesture-change response untested. | Base `3456d56`; changes uncommitted |
| 14 | 2026-11-10 | Use S1–S10, repetitions 3–10, without normalisation. | Within-subject (repetition split): mean 0.812 (SD 0.038, range 0.762–0.869); New-subject — No calibration (10-fold LOSO): mean 0.156 (SD 0.070, range 0.055–0.270). Across 10 subjects, 21,802 scoring windows. | Reference for #15. | n/a | Keep as the comparison baseline. | Base `3456d56`; changes uncommitted |
| 15 | 2026-11-10 | Divide each channel by its calibration RMS from repetitions 1–2. | Within-subject (repetition split): mean 0.812 (SD 0.038, range 0.762–0.869); New-subject — Calibration (10-fold LOSO; RMS uses separate target calibration): mean 0.188 (SD 0.068, range 0.074–0.293). Across 10 subjects, 21,802 scoring windows. | Vs #14: within unchanged; new +0.032. | yes | Keep RMS scaling. It helped 8 of 10 new subjects. | Base `3456d56`; changes uncommitted |
| 16 | 2026-11-10 | Repeat RMS scaling before testing channel alignment. | Within-subject (repetition split): mean 0.812 (SD 0.038, range 0.762–0.869); New-subject — Calibration (10-fold LOSO; separate calibration): mean 0.188 (SD 0.068, range 0.074–0.293). Across 10 subjects, 21,802 scoring windows. | Matches #15, including every prediction. | n/a | Reference for #17. | Base `07c0148`; changes uncommitted |
| 17 | 2026-11-10 | With RMS scaling, rotate channels 1–8 using the strongest g01 calibration channel. Keep 9–10 fixed. | Within-subject (repetition split): mean 0.813 (SD 0.037, range 0.762–0.869); New-subject — Calibration (supervised alignment) (10-fold LOSO; separate calibration): mean 0.160 (SD 0.037, range 0.112–0.220). Across 10 subjects, 21,802 scoring windows. | Vs #16: within +0.001; new −0.028. | no | not kept: 7 of 10 new subjects scored lower. | Base `07c0148`; changes uncommitted |
| 18 | 2026-11-10 | Repeat the no-RMS baseline before testing alignment without scaling. | Within-subject (repetition split): mean 0.812 (SD 0.038, range 0.762–0.869); New-subject — No calibration (10-fold LOSO): mean 0.156 (SD 0.070, range 0.055–0.270). Across 10 subjects, 21,802 scoring windows. | Matches #14, including every prediction. | n/a | Reference for #19. | Base `07c0148`; changes uncommitted |
| 19 | 2026-11-10 | Apply the same g01 alignment rule without RMS scaling. | Within-subject (repetition split): mean 0.812 (SD 0.038, range 0.762–0.873); New-subject — Calibration (supervised alignment) (10-fold LOSO; alignment uses separate calibration): mean 0.139 (SD 0.048, range 0.072–0.194). Across 10 subjects, 21,802 scoring windows. | Vs #18: within approximately unchanged; new −0.018. | no | not kept: new-subject score fell. | Base `07c0148`; changes uncommitted |
| 20 | 2026-11-10 | Repeat the original 50 features with RMS scaling on S1–S10. | Within-subject (repetition split): mean 0.812 (SD 0.038, range 0.762–0.869); New-subject — Calibration (10-fold LOSO; separate RMS calibration): mean 0.188 (SD 0.068, range 0.074–0.293). Across 10 subjects, 21,802 scoring windows. | Matches #15, including every prediction. | n/a | Reference for #21. | Base `07c0148`; changes uncommitted |
| 21 | 2026-11-10 | Replace each MAV with its share of total MAV. Keep the other 40 features. | Within-subject (repetition split): mean 0.826 (SD 0.035, range 0.774–0.867); New-subject — Calibration (10-fold LOSO; separate RMS calibration): mean 0.194 (SD 0.063, range 0.086–0.307). Across 10 subjects, 21,802 scoring windows. | Vs #20: within +0.013; new +0.006. | yes | Keep relative MAV. The new-subject gain is small. | Base `07c0148`; changes uncommitted |
| 22 | 2026-11-10 | Repeat the no-normalisation baseline on S1–S22, repetitions 3–10. | Within-subject (repetition split): mean 0.812 (SD 0.049, range 0.705–0.899); New-subject — No calibration (5-fold subject GroupKFold): mean 0.186 (SD 0.054, range 0.046–0.265). Across 22 subjects, 47,810 scoring windows. | Reference for #23; use this pair for the RMS comparison. | n/a | Reference only. | Base `07c0148`; changes uncommitted |
| 23 | 2026-11-10 | Check the same calibration RMS scaling on all S1–S22. Use the original features. | Within-subject (repetition split): mean 0.812 (SD 0.049, range 0.705–0.899); New-subject — Calibration (5-fold subject GroupKFold; separate target calibration): mean 0.248 (SD 0.062, range 0.068–0.364). Across 22 subjects, 47,810 scoring windows. | Vs #22: within unchanged; new +0.062. Helped 21 of 22 subjects; S8 fell 0.224 → 0.213. | yes | Make RMS scaling the default. Each new user needs calibration. | Base `07c0148`; changes uncommitted |
| 24 | 2026-11-13 | Use all training windows on S1–S5, without RMS scaling. | Within-subject (repetition split): mean 0.786 (SD 0.054, range 0.739–0.879); New-subject — No calibration (5-fold LOSO): mean 0.160 (SD 0.044, range 0.095–0.213). Across 5 subjects, 13,875 windows. | Reference for #25. Slightly different environment from #1. | n/a | Reference only. | Base `6281bb3`; changes uncommitted |
| 25 | 2026-11-13 | Remove the first 2 windows, about 350 ms, from each training repetition. Still score every window. | Within-subject (repetition split): mean 0.777 (SD 0.051, range 0.732–0.865); New-subject — No calibration (5-fold LOSO): mean 0.166 (SD 0.044, range 0.098–0.214). Across 5 subjects, 13,875 scored windows; 1,200 onset windows excluded from training. | Vs #24: within −0.009, all 5 lower; new +0.007, all 5 higher. | no | not kept: within-subject scores fell for all five people. | Base `6281bb3`; changes uncommitted |
| 26 | 2026-11-19 | Repeat the current FFT-based MNF with RMS scaling and relative MAV on S1–S10. | Within-subject (repetition split): mean 0.826 (SD 0.035, range 0.774–0.867); New-subject — Calibration (10-fold LOSO): mean 0.194 (SD 0.063, range 0.086–0.307). Across 10 subjects, 21,802 scoring windows. | Matches the subject scores from #21. | n/a | Reference for #27. | Base `f3aabc1`; changes uncommitted |
| 27 | 2026-11-19 | Replace the ten MNF values with power-weighted mean frequency. Flat channels get 0 Hz. | Within-subject (repetition split): mean 0.825 (SD 0.036, range 0.775–0.870); New-subject — Calibration (10-fold LOSO): mean 0.188 (SD 0.060, range 0.089–0.292). Across 10 subjects, 21,802 scoring windows. | Vs #26: within −0.0003; new −0.0053. Four new subjects improved, six fell. | no | not kept: power-weighted MNF lowered the new-subject score. | Base `f3aabc1`; changes uncommitted |
| 28 | 2026-11-19 | Reuse the all-50-feature result from #26 for the selection test. Data, code, settings and folds matched. | Within-subject (repetition split): mean 0.826 (SD 0.035, range 0.774–0.867); New-subject — Calibration (10-fold LOSO): mean 0.194 (SD 0.063, range 0.086–0.307). Across 10 subjects, 21,802 scoring windows. | Matches #26 exactly; no new fits. | n/a | Reference for #29–30. | Base `f3aabc1`; changes uncommitted |
| 29 | 2026-11-19 | Use tree selection: 100 trees and the median importance cutoff. It kept 25 features. | Within-subject (repetition split): mean 0.824 (SD 0.036, range 0.764–0.867); New-subject — Calibration (10-fold LOSO): mean 0.182 (SD 0.054, range 0.101–0.294). Across 10 subjects, 21,802 scoring windows. | Vs #28: within −0.0019; new −0.0121. Three new subjects improved, seven fell. Worst rose 0.086 → 0.101. | no | not kept: most new subjects scored lower. | Base `f3aabc1`; changes uncommitted |
| 30 | 2026-11-19 | Use the L1 linear-SVM selector, C=0.1. It kept 47–50 features within-subject, mean 49.22, and 50 new-subject. | Within-subject (repetition split): mean 0.826 (SD 0.035, range 0.774–0.868); New-subject — Calibration (10-fold LOSO): mean 0.194 (SD 0.063, range 0.086–0.307). Across 10 subjects, 21,802 scoring windows. | Vs #28: within +0.0004; new predictions identical. | no | not kept: L1 removed few features and added a fit. | Base `f3aabc1`; changes uncommitted |
| 31 | 2026-11-19 | Reuse the balanced-weight result from #28 for the S1–S10 imbalance test. | Within-subject (repetition split): mean 0.826 (SD 0.035, range 0.774–0.867); New-subject — Calibration (10-fold LOSO): mean 0.194 (SD 0.063, range 0.086–0.307). Across 10 subjects, 21,802 scoring windows. | Matches #28 exactly; no new fits. | n/a | Keep balanced weights after comparing #32; the gain is small. | Base `f3aabc1`; changes uncommitted |
| 32 | 2026-11-19 | Turn off class weights on the same S1–S10 data and folds. | Within-subject (repetition split): mean 0.824 (SD 0.035, range 0.776–0.868); New-subject — Calibration (10-fold LOSO): mean 0.192 (SD 0.067, range 0.080–0.315). Across 10 subjects, 21,802 scoring windows. | Vs #31: within −0.0016; new −0.0021. Rare-gesture recall 0.243 vs 0.253; five new subjects improved, five fell. | no | not kept: both means and rare-gesture recall fell. | Base `f3aabc1`; changes uncommitted |
| 33 | 2026-11-19 | Run the current pipeline with balanced weights on all S1–S22. | Within-subject (repetition split): mean 0.830 (SD 0.047, range 0.739–0.910); New-subject — Calibration (5-fold subject GroupKFold): mean 0.246 (SD 0.067, range 0.066–0.358). Across 22 subjects, 47,810 scoring windows. | Reference for #34. This uses five subject folds, unlike #31. | n/a | Keep the current setting; #33–34 are close and mixed. | Base `f3aabc1`; changes uncommitted |
| 34 | 2026-11-19 | Turn off class weights on the same S1–S22 data and folds. | Within-subject (repetition split): mean 0.828 (SD 0.048, range 0.734–0.914); New-subject — Calibration (5-fold subject GroupKFold): mean 0.247 (SD 0.067, range 0.060–0.369). Across 22 subjects, 47,810 scoring windows. | Vs #33: within −0.0020; new +0.0014. Rare-gesture recall 0.2168 vs 0.2180; twelve new subjects improved, ten fell. | no | not kept: small new-subject gain with a within-subject loss. | Base `f3aabc1`; changes uncommitted |
| 35 | 2026-11-20 | Updated protocol on S1–S22; imbalance=`balanced`. All training-subject windows retained; within-subject RMS fitted inside each fold. | Within-subject — training-fold RMS: mean 0.809 (SD 0.047, range 0.728–0.887); New-subject — Calibration: mean 0.255 (SD 0.064, range 0.059–0.361); New-subject — calibration rule, all windows (not pure Calibration): mean 0.256 (SD 0.064, range 0.072–0.361). Across 22 subjects. | Calibration change vs #35: +0.0000. | n/a | Balanced weights kept under the updated protocol. | Base `f3aabc1`; changes uncommitted |
| 36 | 2026-11-20 | Updated protocol on S1–S22; imbalance=`none`. All training-subject windows retained; within-subject RMS fitted inside each fold. | Within-subject — training-fold RMS: mean 0.809 (SD 0.047, range 0.727–0.886); New-subject — Calibration: mean 0.260 (SD 0.065, range 0.059–0.367); New-subject — calibration rule, all windows (not pure Calibration): mean 0.260 (SD 0.065, range 0.069–0.363). Across 22 subjects. | Calibration change vs #35: +0.0042. | no | not kept: Calibration gain fell below +0.005. | Base `f3aabc1`; changes uncommitted |
| 37 | 2026-11-20 | Updated protocol on S1–S22; imbalance=`balanced_subsample`. All training-subject windows retained; within-subject RMS fitted inside each fold. | Within-subject — training-fold RMS: mean 0.809 (SD 0.046, range 0.721–0.885); New-subject — Calibration: mean 0.254 (SD 0.064, range 0.061–0.361); New-subject — calibration rule, all windows (not pure Calibration): mean 0.256 (SD 0.064, range 0.074–0.358). Across 22 subjects. | Calibration change vs #35: -0.0016. | no | not kept: Calibration score fell. | Base `f3aabc1`; changes uncommitted |
| 38 | 2026-11-20 | Updated protocol on S1–S22; imbalance=`resample`. All training-subject windows retained; within-subject RMS fitted inside each fold. | Within-subject — training-fold RMS: mean 0.809 (SD 0.046, range 0.726–0.886); New-subject — Calibration: mean 0.256 (SD 0.063, range 0.064–0.358); New-subject — calibration rule, all windows (not pure Calibration): mean 0.256 (SD 0.064, range 0.069–0.358). Across 22 subjects. | Calibration change vs #35: +0.0010. | no | not kept: Calibration gain fell below +0.005. | Base `f3aabc1`; changes uncommitted |
| 39 | 2026-11-20 | Repeat current50 reference on S1–S22. | Within-subject — training-fold RMS: mean 0.809 (SD 0.047, range 0.728–0.887); New-subject — Calibration: mean 0.255 (SD 0.064, range 0.059–0.361); New-subject — calibration rule, all windows (not pure Calibration): mean 0.256 (SD 0.064, range 0.072–0.361). Across 22 subjects. | Matches #35 predictions exactly. | n/a | Exact repeat of the current 50-feature reference. | Base `f3aabc1`; changes uncommitted |
| 40 | 2026-11-20 | Add strongest ring share and concentration; 52 features on S1–S22. | Within-subject — training-fold RMS: mean 0.809 (SD 0.047, range 0.723–0.881); New-subject — Calibration: mean 0.254 (SD 0.065, range 0.060–0.360); New-subject — calibration rule, all windows (not pure Calibration): mean 0.255 (SD 0.065, range 0.072–0.359). Across 22 subjects. | Vs #39: all-window new-subject -0.0010; within -0.0005. | no | not kept: both mean scores fell. | Base `f3aabc1`; changes uncommitted |
| 41 | 2026-11-20 | All 50; current S1–S22 protocol. Notebook: `run_selection25("All 50")`. | Within-subject — training-fold RMS: mean 0.809 (SD 0.047, range 0.728–0.887); New-subject — Calibration: mean 0.255 (SD 0.064, range 0.059–0.361); New-subject — calibration rule, all windows: mean 0.256 (SD 0.064, range 0.072–0.361). | Exact repeat of #39 predictions. | n/a | Exact repeat. All 50 features remained the reference. | Base `f3aabc1`; changes uncommitted |
| 42 | 2026-11-20 | Tree: top 25; current S1–S22 protocol. | Within-subject — training-fold RMS: mean 0.809 (SD 0.046, range 0.731–0.885); New-subject — Calibration: mean 0.241 (SD 0.063, range 0.063–0.348); New-subject — calibration rule, all windows: mean 0.243 (SD 0.064, range 0.069–0.346). | Vs #41: all-window new-subject -0.0136; within -0.0008. | no | not kept: lower new-subject score with 25 features. | Base `f3aabc1`; changes uncommitted |
| 43 | 2026-11-20 | L1: top 25; current S1–S22 protocol. | Within-subject — training-fold RMS: mean 0.809 (SD 0.046, range 0.726–0.882); New-subject — Calibration: mean 0.242 (SD 0.061, range 0.064–0.342); New-subject — calibration rule, all windows: mean 0.242 (SD 0.061, range 0.077–0.344). | Vs #41: all-window new-subject -0.0137; within -0.0006. | no | not kept: lower new-subject score with 25 features. | Base `f3aabc1`; changes uncommitted |
| 44 | 2026-11-20 | 200 ms with current RMS/features, S1–S10; shared 300 ms source windows. | Within-subject — training-fold RMS: mean 0.814 (SD 0.041, range 0.754–0.880); New-subject — Calibration: mean 0.195 (SD 0.072, range 0.071–0.331); New-subject — calibration rule, all windows: mean 0.194 (SD 0.067, range 0.074–0.313). | Matched reference; not the earlier 22-subject baseline. | n/a | Reference. 200 ms remained the default. | Base `f3aabc1`; changes uncommitted |
| 45 | 2026-11-20 | 100 ms with current RMS/features, S1–S10; shared 300 ms source windows. | Within-subject — training-fold RMS: mean 0.796 (SD 0.040, range 0.736–0.857); New-subject — Calibration: mean 0.191 (SD 0.060, range 0.083–0.302); New-subject — calibration rule, all windows: mean 0.191 (SD 0.057, range 0.086–0.287). | Vs #44: all-window new-subject -0.0032; within -0.0179. | no | not kept: both mean scores fell. | Base `f3aabc1`; changes uncommitted |
| 46 | 2026-11-20 | 300 ms with current RMS/features, S1–S10; shared 300 ms source windows. | Within-subject — training-fold RMS: mean 0.827 (SD 0.039, range 0.768–0.887); New-subject — Calibration: mean 0.195 (SD 0.066, range 0.086–0.319); New-subject — calibration rule, all windows: mean 0.196 (SD 0.063, range 0.089–0.303). | Vs #44: all-window new-subject +0.0019; within +0.0135. | no | not kept: all-window gain fell below +0.005. | Base `f3aabc1`; changes uncommitted |
| 47 | 2026-11-20 | Fresh current-pipeline reference, S1–S10, 200 ms; all training repetitions retained. | Within-subject — training-fold RMS: mean 0.812 (SD 0.043, range 0.748–0.885); New-subject — Calibration: mean 0.196 (SD 0.062, range 0.086–0.298); New-subject — calibration rule, all windows: mean 0.197 (SD 0.059, range 0.091–0.282). | Matched reference for #48; not the shared-300-ms-window experiment. | n/a | Keep as reference. | Base `f3aabc1`; changes uncommitted |
| 48 | 2026-11-20 | Add training-only ring shifts −1/+1, channels 1–8; keep channels 9–10 fixed. Same S1–S10 recordings, folds and test windows as #47. | Within-subject — training-fold RMS: mean 0.780 (SD 0.046, range 0.727–0.858); New-subject — Calibration: mean 0.209 (SD 0.037, range 0.157–0.270); New-subject — calibration rule, all windows: mean 0.211 (SD 0.036, range 0.163–0.270). | Vs #47: all-window new-subject +0.0141; within −0.0325. Calibration S2: 0.086 → 0.203; g09 recall worsened. | no | not kept: within-subject loss exceeded 0.005. | Base `f3aabc1`; changes uncommitted |
| 49 | 2026-11-20 | Fresh current-pipeline reference, S1–S20, five subject folds and five repetition folds per person. | Within-subject — training-fold RMS: mean 0.805 (SD 0.046, range 0.728–0.885); New-subject — Calibration: mean 0.260 (SD 0.069, range 0.060–0.357); New-subject — calibration rule, all windows: mean 0.260 (SD 0.066, range 0.076–0.345). | Matched reference for #50. | n/a | Keep as reference. | Base `f3aabc1`; changes uncommitted |
| 50 | 2026-11-20 | Training-only ring shifts −1/+1 on S1–S20; same windows and folds as #49, channels 9–10 fixed. | Within-subject — training-fold RMS: mean 0.768 (SD 0.051, range 0.660–0.858); New-subject — Calibration: mean 0.253 (SD 0.037, range 0.205–0.346); New-subject — calibration rule, all windows: mean 0.254 (SD 0.036, range 0.208–0.340). | Vs #49: all-window new-subject −0.0060; within −0.0374. Calibration S2: 0.060 → 0.263, but only 6/20 new subjects improved. | no | not kept: both mean scores fell. | Base `f3aabc1`; changes uncommitted |
| 51 | 2026-11-21 | Fresh S1–S10 reference for correlations and weak shifts; current RMS/relative-MAV pipeline. | Within-subject — training-fold RMS: mean 0.812 (SD 0.043, range 0.748–0.885); New-subject — Calibration: mean 0.196 (SD 0.062, range 0.086–0.298); New-subject — calibration rule, all windows: mean 0.197 (SD 0.059, range 0.091–0.282). | Every prediction exactly matches #47. | n/a | Reference for #52–53. | Base `f3aabc1`; changes uncommitted |
| 52 | 2026-11-21 | Add eight adjacent ring-channel correlations; 58 features, same S1–S10 folds/windows as #51. | Within-subject — training-fold RMS: mean 0.813 (SD 0.043, range 0.745–0.881); New-subject — Calibration: mean 0.195 (SD 0.068, range 0.074–0.312); New-subject — calibration rule, all windows: mean 0.194 (SD 0.065, range 0.078–0.296). | Vs #51: all-window −0.0022; within +0.0002. | no | not kept: lower all-window new-subject score. | Base `f3aabc1`; changes uncommitted |
| 53 | 2026-11-21 | Training-only shifts, original row weight 1 and each shifted copy 0.1; 50 features, same S1–S10 folds/windows as #51. | Within-subject — training-fold RMS: mean 0.811 (SD 0.041, range 0.754–0.879); New-subject — Calibration: mean 0.211 (SD 0.046, range 0.150–0.314); New-subject — calibration rule, all windows: mean 0.210 (SD 0.043, range 0.156–0.303). | Vs #51: all-window +0.0138; within −0.0014. | yes (exploratory) | Passed on S1–S10. Retested on S1–S20 (#55) before adoption. | Base `f3aabc1`; changes uncommitted |
| 54 | 2026-11-21 | Fresh S1–S20 reference for the fixed weak-shift check. | Within-subject — training-fold RMS: mean 0.805 (SD 0.046, range 0.728–0.885); New-subject — Calibration: mean 0.260 (SD 0.069, range 0.060–0.357); New-subject — calibration rule, all windows: mean 0.260 (SD 0.066, range 0.076–0.345). | Every prediction exactly matches #49. | n/a | Reference for #55. | Base `f3aabc1`; changes uncommitted |
| 55 | 2026-11-21 | Training-only shifts, original weight 1 and each copy 0.1; 50 features, same S1–S20 folds/windows as #54. | Within-subject — training-fold RMS: mean 0.803 (SD 0.045, range 0.722–0.879); New-subject — Calibration: mean 0.263 (SD 0.047, range 0.202–0.371); New-subject — calibration rule, all windows: mean 0.264 (SD 0.044, range 0.207–0.362). | Vs #54: all-window +0.0031; within −0.0022. Calibration S2: 0.060 → 0.202. | no | not kept: all-window gain fell below +0.005. | Base `f3aabc1`; changes uncommitted |
| 56 | 2026-11-21 | Tree top 25 on S1–S20, fitted per training fold. Same folds and windows as #54–55. | Within-subject mean 0.804 (SD 0.045, range 0.731–0.879); new-subject Calibration mean 0.242 (SD 0.063, range 0.057–0.329); new-subject calibration rule, all windows mean 0.245 (SD 0.062, range 0.062–0.322). | Vs #54: all-window −0.0157; within −0.0009. | no | not kept: selection lowered the all-window score. | Base `f3aabc1`; changes uncommitted |
| 57 | 2026-11-21 | Tree top 25 plus weak shifts, copy weight 0.1. Same selected columns as #56, same folds and windows as #54–56. | Within-subject mean 0.801 (SD 0.045, range 0.718–0.876); new-subject Calibration mean 0.246 (SD 0.041, range 0.198–0.348); new-subject calibration rule, all windows mean 0.249 (SD 0.040, range 0.206–0.343). | All-window +0.0043 vs #56 and −0.0114 vs #54. Calibration bottom-five mean 0.206 vs 0.209 for #55. | no | not kept: selection lowered the all-window score versus #54. | Base `f3aabc1`; changes uncommitted |
| 58 | 2026-11-21 | RMS floor at 20% of each person's median ring-channel scale, channels 1–8. Same S1–S22 folds/windows as #41. | Within-subject mean 0.810 (SD 0.047, range 0.728–0.886); new-subject Calibration mean 0.235 (SD 0.062, range 0.057–0.335); new-subject calibration rule, all windows mean 0.237 (SD 0.062, range 0.065–0.331). | Vs #41: all-window −0.0191; within +0.0009. | no | not kept: lower all-window new-subject score. | Base `f3aabc1`; changes uncommitted |
| 59 | 2026-11-21 | Add ten signed half-window contrasts. Same S1–S22 folds/windows as #41; 60 features. | Within-subject mean 0.810 (SD 0.046, range 0.725–0.882); new-subject Calibration mean 0.259 (SD 0.064, range 0.068–0.371); new-subject calibration rule, all windows mean 0.260 (SD 0.065, range 0.078–0.369). | Vs #41: all-window +0.0035; within +0.0008. Calibration onset 0.209 → 0.221. | no | not kept: all-window gain fell below +0.005. | Base `f3aabc1`; changes uncommitted |
| 60 | 2026-11-21 | Combine ten rise/fall contrasts with no class weights. S1–S22, matched to #36, #41 and #59. | Within-subject mean 0.809 (SD 0.048, range 0.724–0.884); new-subject Calibration mean 0.256 (SD 0.065, range 0.062–0.361); new-subject calibration rule, all windows mean 0.257 (SD 0.065, range 0.072–0.361). | Vs #41: all-window +0.0013, within −0.0003; all-window gain smaller than either individual change. | no | not kept: all-window gain fell below +0.005. | Base `f3aabc1`; changes uncommitted |
| 61 | 2026-11-21 | Weak shifts with 50 features and copy weight 0.1, S1–S22. Same folds and windows as #41. Notebook: `run_rise_shift('Weak shifts', rise_fall=False)`. | Within-subject mean 0.807 (SD 0.047, range 0.722–0.888); new-subject Calibration mean 0.261 (SD 0.044, range 0.194–0.361); new-subject calibration rule, all windows mean 0.262 (SD 0.043, range 0.192–0.357). | Vs #41: all-window +0.0055, within −0.0021. Calibration bottom five 0.175 → 0.212. | yes | Kept as the preferred development candidate for the follow-up. Final freeze pending. | Base `f3aabc1`; changes uncommitted |
| 62 | 2026-11-21 | Weak shifts with 60 features, moving rise/fall with each channel. Same folds and windows as #41, #59 and #61. Notebook: `run_rise_shift('Rise/fall + weak shifts', rise_fall=True)`. | Within-subject mean 0.808 (SD 0.048, range 0.719–0.887); new-subject Calibration mean 0.262 (SD 0.044, range 0.209–0.358); new-subject calibration rule, all windows mean 0.262 (SD 0.043, range 0.209–0.355). | Vs #41: all-window +0.0059, within −0.0014. Adds +0.0004 all-window relative to #61. | no | not kept: only +0.0004 on top of weak shifts alone (#61). | Base `f3aabc1`; changes uncommitted |
| 63 | 2026-11-21 | Tree top 25 of 60 with rise/fall and weak shifts, S1–S22. Selector fit on original training rows; same windows and folds as #62. Notebook: `emg-rise-shift-top25-run`. | Within-subject mean 0.805 (SD 0.046, range 0.716–0.883); new-subject Calibration mean 0.242 (SD 0.043, range 0.179–0.345); new-subject calibration rule, all windows mean 0.243 (SD 0.044, range 0.174–0.345). | Vs #62: all-window −0.0188; within −0.0033. All rise/fall features dropped. Vs preferred #61: all-window −0.0184; within −0.0026. | no | not kept: selection lowered both means and dropped all rise/fall features. | Base `f3aabc1`; changes uncommitted |
| 64 | 2026-11-30 | Replace the weak-shift forest with a balanced linear SVM (C=1, seed 0). Same S1–S22 folds, windows, 50 features and training shifts. Notebook: `emg-linear-svm-compare`. | Within-subject mean 0.744 (SD 0.051, range 0.634–0.834); new-subject Calibration mean 0.252 (SD 0.058, range 0.092–0.357); new-subject calibration rule, all windows mean 0.252 (SD 0.056, range 0.092–0.344). | Vs #61: all-window −0.0096; within −0.0634. Calibration S2: 0.204 → 0.092. | no | not kept: all three means fell. Keep the weak-shift forest. | Base `f720c04`; changes uncommitted |

## Decision after the shift and feature tests — 2026-11-21

For the final pipeline review, prefer **weak training shifts with all 50 original features** (#61). Against our unshifted pipeline (#41), weak shifts gained **0.0055** on all-window new-subject macro-F1 and lost **0.0021** within-subject. The new-subject Calibration bottom-five mean rose from **0.175 to 0.212**, though the mean gain disappeared in a sensitivity check excluding S2.

Rise/fall added only **0.0004** on top of weak shifts (#62). The tree top-25 version (#63) lowered the all-window mean by **0.0188** and dropped all rise/fall features. Use balanced class weights and the existing RMS rule with the preferred candidate. The final freeze and expected-score registration are separate steps.

## Choices in brief

| Part | What we kept | Why |
|---|---|---|
| Extra smoothing | None | Moving averages did not help. Savitzky–Golay gave a small gain on new subjects but a small loss within subjects. |
| Window length | 200 ms | 300 ms scored higher, but we have not checked how it responds when gestures change. |
| Channel scaling | Calibration RMS | The 22-subject check improved new-subject scores for 21 of 22 people. |
| Channel alignment | Original order | The g01-based shift lowered the new-subject mean with and without RMS scaling. |
| Feature extraction | Relative MAV plus the other four features | Both means rose, with the same 50 features and no extra calibration. |
| Mean frequency | Current FFT version | The power-based replacement did not improve scores. |
| Feature selection | All 50 features | Tree top-25 lowered new-subject performance with and without weak shifts. L1 initially kept all 50 in new-subject mode, and forcing it to keep 25 lowered the score. |
| Imbalance handling | `balanced` | Four-option comparison under the updated protocol; Keep balanced weights. None of the other options met the improvement rule. No weights had the highest Calibration mean, but its unrounded gain was 0.0042, below the declared 0.005 cutoff. |
| Gesture onset | Keep all windows | Removing onset windows from training lowered within-subject performance. |

## What happened in each test

### Smoothing — 2026-10-15 and 2026-11-04, #2–10

We first compared no smoothing with past-only moving averages of 3 and 5 samples: 30 and 50 ms at 100 Hz (`smooth_samples=1, 3, 5`). Those S1–S5 runs are #2–4. The largest new-subject gain was only +0.004, while within-subject scores fell. We kept the original envelope.

We then switched to the supplied `adapter.denoise()` helper, as requested, and repeated the same widths on S1–S5 (#5–7, 13,875 windows). Its moving average uses samples on both sides and pads with zeros. The earlier filter used only current/past samples and did not pad with zeros, so these are different implementations. The helper did not improve the results either.

On S1–S22 we compared the original envelope, a 5-sample moving average, and Savitzky–Golay with `win=5`, `savgol_order=2` (#8–10, 60,182 windows). Moving average lowered both means. Savitzky–Golay changed the new-subject mean (No calibration) from 0.176 to 0.179 and the within-subject mean from 0.795 to 0.792. We kept no extra smoothing.

The moving average lowers edge values because of zero padding. Savitzky–Golay uses nearest-value padding and produced 0.0079% negative channel samples; we left those outputs as returned. Both helper filters use later samples within the window. These runs do not measure live-controller delay.

The tested settings were written down before each comparison. The current notebook uses `DenoiseEMGTrack` and `smoothing_configs`; it moves time to the last axis for the helper and moves it back afterwards. Only `preprocess`, `broadband`, `win` and `savgol_order` are registered. No extra widths, Gaussian smoothing or clipping steps were tried.

### Window length — 2026-11-04, #11–13

We compared 100, 200 and 300 ms on 22 subjects, keeping the 150 ms step. Each method used the same 58,446 prediction times: load valid 300 ms slices, then take their last 10, 20 or 30 samples.

300 ms scored highest: 0.810 within-subject and 0.188 new-subject (No calibration). At 200 ms those scores were 0.798 and 0.184 (No calibration); at 100 ms they were 0.775 and 0.181 (No calibration). We kept 200 ms because the small new-subject gain did not settle the response-time trade-off. We did not test gesture-change response.

The common slices leave out some boundary windows that shorter windows could use. Also, a 100 ms window with a 150 ms step leaves 50 ms gaps. Keep `window_subject_count=22` to reproduce this run. Setting it to 10 is an option for a later test; no ten-subject window test was run here.

### RMS scaling — 2026-11-10, #14–15 and #22–23

For each person, we calculated ten channel RMS values from repetitions 1–2, then divided their scoring signals by those values. Gesture labels were not used to calculate the scales. A zero scale would use 1; none occurred in these runs. The calculation uses the loaded overlapping windows, so overlapping samples count more than once.

On S1–S10, the new-subject mean rose from 0.156 (No calibration) to 0.188 (Calibration), a gain of 0.032. Eight people improved; S4 and S8 scored lower. Within-subject predictions were identical. There were 5,773 calibration windows and 21,802 scoring windows.

On S1–S22, the new-subject mean rose from 0.186 (No calibration) to 0.248 (Calibration), a gain of 0.062. It helped 21 of 22 people. The median gain was 0.072 and the largest was 0.106. Only S8 fell, from 0.224 (No calibration) to 0.213 (Calibration). Within-subject predictions were again identical. There were 12,372 calibration and 47,810 scoring windows: 60,182 total. We made RMS scaling the default.

These two gain sizes are not directly comparable: the larger test uses five subject folds and more training people. Even the original ten people gained 0.061 on average in that larger run, compared with 0.032 under ten-subject LOSO. This test used absolute MAV; the later weighting test uses relative MAV and answers a different question.

### Channel alignment — 2026-11-10, #16–19

We used known g01 calibration repetitions 1–2 to find the strongest channel among channels 1–8. We rotated those channels so the strongest one came first, then used that same rotation for all gestures. Channels 9–10 stayed fixed, following the [DB1 electrode layout](https://ninapro.hevs.ch/instructions/DB1.html).

With RMS scaling, new-subject mean fell from 0.188 (Calibration) to 0.160 (Calibration with supervised alignment). Three people improved and seven fell. The worst new-subject score rose from 0.074 (Calibration) to 0.112 (Calibration with supervised alignment), but the average loss was 0.028. The within-subject gain was only 0.001; changing column order also changes a forest's random feature choices.

We tried the same rule without RMS scaling. New-subject mean fell from 0.156 (No calibration) to 0.139 (Calibration with supervised alignment), a loss of 0.018. Five people improved and five fell; within-subject mean changed by −0.00019. Removing RMS changed the chosen shift for 9 of 10 people but did not make the rule useful.

The g01 peak matched between the two calibration repetitions for only 5 of 10 people with RMS and 4 of 10 without it. We kept the original channel order. This rejects this particular rule, not every possible alignment method. No other reference gesture or rotation was searched. This was supervised calibration because selecting g01 used gesture labels. It is a CV-only experiment under the new guidance and cannot be used for hold-out normalisation. It was rejected.

### Relative MAV — 2026-11-10, #20–21

We replaced each channel's MAV with its MAV divided by total MAV across all ten channels in that window. RMS, waveform length, variance and MNF stayed unchanged: 50 features in both versions. Zero-activity windows get zero shares.

Within-subject mean rose from 0.812 to 0.826; the unrounded change was +0.013. New-subject mean (Calibration) rose from 0.188 to 0.194, a change of +0.006. Nine people improved within-subject and one fell; six improved new-subject and four fell.

We kept relative MAV. The gain on new subjects is small, but it describes the distribution of activity across channels and needs no extra recordings or calibration. We first marked it as an option, then chose it after reviewing #21; that decision did not add another test.

### Gesture onset — 2026-11-13, #24–25

On S1–S5, without RMS scaling, we removed the first 2 windows of each repetition from training: about 350 ms, 1,200 windows total. Both methods still scored all 13,875 windows, including gesture starts.

Within-subject mean fell from 0.786 to 0.777, with all five people lower. New-subject mean (No calibration) rose from 0.160 to 0.166, with all five higher. The unrounded changes were −0.009 and +0.007. We kept all windows because the new-subject gain came with a within-subject loss. This was not a test of the current 22-subject RMS pipeline.

Gesture starts were difficult: 0.687 ± 0.133 within-subject and 0.108 ± 0.039 new-subject (No calibration), near the 0.083 uniform-guessing reference. Scoring only steady windows raised the baseline to 0.794 within-subject / 0.163 new-subject (No calibration) because it left out difficult cases, not because the model improved.

### Mean frequency — 2026-11-19, #26–27

We changed only the ten MNF values, keeping RMS scaling and relative MAV. The original uses FFT magnitude. The replacement uses power from `scipy.signal.periodogram`: all 20 samples, a boxcar window, mean removal, one-sided output and density scaling. Mean frequency is `sum(frequency * power) / sum(power)`. Both versions have 50 features.

The power-based version changed within-subject mean by −0.0003 and new-subject mean by −0.0053. Four new subjects improved and six fell. We kept the original MNF.

The replacement also sets flat channels to 0 Hz. The original adds `1e-12` to every frequency bin, which gives a flat channel about 25 Hz. That value is an artifact, not muscle activity. Keeping the original version does not make that artifact meaningful. With 20 samples at 100 Hz, the frequency spacing is 5 Hz; these are envelope frequencies, not raw-EMG frequencies.

### Feature selection — 2026-11-19, #28–30

We compared all 50 features, tree selection, and L1 selection at `C=0.1`. Tree used 100 trees and the median importance cutoff. The menu's “lasso” option is actually a scaled L1 linear SVM: `dual=False`, `max_iter=50000`, importance threshold `1e-5`. Both selectors were fitted inside each training fold. They ignore `select_k`.

Tree kept 25 features. Within-subject mean fell by 0.0019 and new-subject mean by 0.0121. Seven of ten new subjects scored lower. Its worst new-subject score (Calibration) improved from 0.086 to 0.101, but most people lost performance. In every new-subject fold it kept all relative-MAV and RMS features, added five waveform-length features, and dropped variance/MNF.

L1 kept all 50 features in every new-subject fold, giving identical predictions to the reference. Within-subject it kept 47–50, averaging 49.22, and raised the mean by only 0.0004: six people improved, two fell and two were unchanged. We kept all 50 without a selector. This only tests those fixed settings; we did not search other cutoffs or C values. All 50 values were still calculated before either selector ran.

The earlier five-subject check in #1 also kept all features: ANOVA with k=25 changed new-subject mean (No calibration) from 0.161 to 0.132, while L1 C=0.1 kept 46–50 and matched the original predictions. That used the older features and is separate from #28–30.

Using all extracted features is a valid choice in the literature too. [Atzori et al. (2014)](https://pmc.ncbi.nlm.nih.gov/articles/PMC4421935/) obtained their best DB1 result with a random forest and the full combined feature set. [Ullah et al. (2020)](https://arxiv.org/html/2002.00461v4) found accuracy/computation trade-offs between feature combinations on DB2/DB3. Those are different setups. Our reason for keeping all 50 is the comparison above, not a claim that selection never helps EMG.

### Class weights — 2026-11-19, #31–34

On S1–S10, class counts ranged from 1,641 to 2,053 windows, a ratio of 1.25. Training-fold ratios were 1.21–1.34 for new-subject and 1.40–2.01 within-subject. Balanced weights give less frequent training gestures more weight; no samples are added. The weights use each training fold's counts, not counts from the whole dataset. The [scikit-learn documentation](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html) gives the calculation: `n_train / (12 * class_training_count)`.

On ten subjects, balanced weights scored slightly higher: +0.0016 within-subject and +0.0021 new-subject. Six people preferred weights within-subject; five preferred each setting new-subject. For the three least frequent gestures, g09/g04/g11, mean new-subject recall (Calibration) was 0.253 with weights and 0.243 without. Within-subject it was 0.792 vs 0.789. The largest class, g03, had 0.019 higher new-subject recall without weights.

We repeated the comparison on all 22 people. Counts ranged from 3,667 to 4,502, ratio 1.23. Training-fold ratios were 1.21–1.27 new-subject and 1.40–2.69 within-subject. The old #33–34 results were close and mixed: balanced was +0.0020 within-subject, helping 14 people; no weights was +0.0014 new-subject, helping 12. Worst new-subject scores (Calibration) were 0.066 with weights and 0.060 without; best scores were 0.358 and 0.369.

The larger pool's three least frequent gestures were g11 (3,667), g10 (3,674) and g09 (3,741). Their mean new-subject recall (Calibration) was nearly tied: 0.2180 with weights vs 0.2168 without. Within-subject it was 0.8118 vs 0.8040. Weighting helped g11 on new subjects; no weights helped g09/g10. These are different gestures from the three least frequent ones in the ten-subject pool.

We kept balanced weights, as planned if the larger result was close or mixed. The ten-subject new-subject advantage did not repeat. No weighting is also reasonable here. Those historical runs did not try other settings. The new four-option run adds resampling and per-tree weights; SMOTE and ADASYN remain untested.

## S2 calibration check — 2026-11-20

This is a signal inspection, not a new model experiment. In the current **new-subject Calibration** result (#35), S2 has macro-F1 **0.059** versus the **0.255** mean. We compared only repetition-1–2 signals from S2 with all other 21 development subjects. Gesture labels, scoring repetitions and S23–S27 were not used.

**Channel 7 is the main lead.**

| Channel 7 check | S2 | Other 21 subjects |
|---|---:|---:|
| Raw calibration RMS, DB1 envelope units | 0.0555 | 0.1030–2.2899 |
| Flat 200 ms calibration windows | 21.9% | Maximum 12.0% |
| Median window MAV share after RMS scaling | 3.2% | 5.6–14.8% |
| Peak / calibration RMS | 5.90 | 2.04–7.13 |

Channel 7's raw RMS is about 8% of the other-subject median. It is weak in both calibration repetitions: repetition 2 / repetition 1 RMS is 0.83. RMS scaling does not remove its low typical relative activity. Channel 2 instead has a higher median MAV share after scaling: 14.9% versus 1.4–13.2% in the others.

S2's median channel RMS lies inside the other-subject range. Its repetition-2 / repetition-1 ratios across channels are 0.80–1.16, inside the overall other-subject range of 0.56–1.83. Channel 8's ratio, 0.80, is slightly below the other subjects' channel-8 range, 0.86–1.83. This does not show an extreme overall calibration-repeat change. The channel-7 peak ratio is also within the others' range, so we have not established a spike artifact.

The useful lead is low, intermittent channel-7 activity, rather than a simple overall scale difference. It does not prove electrode failure or explain S2's score by itself. The channel is not completely dead, and a quiet, quantised envelope can contain flat windows. Activity, gesture durations, anatomy, placement and contact can all affect these unlabelled comparisons.

Keep the pipeline unchanged. Do not drop or rotate a channel just for S2. Any follow-up fix needs its own comparison across all 22 subjects. No new model fits were run and `EXPECTED_SCORE.md` is unchanged.

The notebook has the code and a four-panel plot. Each box compares one statistic per other subject, so longer recordings do not get more weight across subjects. RMS uses the same overlapping-window weighting as the pipeline. Replacing every scoring signal with NaN and changing all gesture labels left every inspection statistic identical; RMS also matched the current pipeline helper exactly.

## g09, g12 and g11 plots — 2026-11-20

Added the plots to the notebook. The channel plot compares S2 with the other 21 subjects. It uses the model's relative MAV after RMS scaling: take the median for each calibration repetition, then average the two. The shading shows the middle 50% across other subjects, not a confidence interval.

Two more figures show the complete movements for S1, S2 and S3, with repetitions 1 and 2 separate. They use original MAT samples, the same colour scale and elapsed seconds. Overlapping windows are not stitched together, and shorter movements are not stretched.

What we can see:

- S2 uses channel 4 much more strongly for g09 and g12 than the other-subject median. Its g11 pattern is different. The mismatch is not just channel 7.
- The three profiles overlap a lot across the other subjects. This summary does not show a single channel that separates them clearly.
- In both repetitions, g12 lasts longer than g11 in S1 but shorter in S2. Duration is not a consistent shortcut across these people. A full movement also rises and falls, so one whole-movement slope could hide both changes.

The model only sees 200 ms, not these complete movements. We have not chosen or tested another feature yet. Only repetitions 1–2 were plotted. Gesture labels located the examples; RMS was still fitted without them. No model settings, scores or final-test estimate changed. S23–S27 remain unused.

## Historical failure report from #33 — 2026-11-20

We checked the saved predictions from #33. No models were retrained for this diagnostic. These are historical results from the earlier protocol, not diagnostics of the new four-option run.

S2 is the clearest problem: new-subject macro-F1 (Calibration) is 0.066, against the 0.246 Calibration average, but within-subject it reaches 0.795. The model can recognise that person's gestures much better when it has trained on their other repetitions.

| Weakest new subjects | Within-subject (old fixed calibration) | New-subject — Calibration |
|---|---:|---:|
| S2 | 0.795 | 0.066 |
| S7 | 0.858 | 0.156 |
| S22 | 0.868 | 0.178 |
| S8 | 0.862 | 0.195 |
| S9 | 0.843 | 0.197 |

New-subject recall (Calibration) is only 7.8% for g09 and 8.9% for g12, despite 3,741 and 4,045 examples. Of all g09 windows, 17.2% were predicted as g11; for g12, 16.2% were predicted as g11. Those confusion percentages pool windows; the recall numbers give each person equal weight.

This fits the downstream table's “worst subject far below the mean” row. The low-recall warning matters too, although our overall new-subject score is low rather than good. Class weighting did little, so the next useful question is how features and channel positions change between people.

The earlier L1 result also needs a careful reading: it kept all 50 new-subject features at C=0.1, so that test did not actually remove any columns. Smaller C, not `select_k`, would be the relevant knob in a later L1 test. We did not rerun a leaky split or measure training accuracy here. Within-subject and new-subject are both held-out scores; their gap is not a train/test gap.

### Earlier proposal: shifted training copies

**Update:** tested on S1–S10 (#47–48) and S1–S20 (#49–50). On 20 subjects both averages fell; keep the current pipeline. See the results near the top of this file.

Keep each training example and add two copies with ring channels 1–8 shifted one place left/right. Move each channel's five features together; keep channels 9–10 fixed. Add copies only after splitting the folds, before fitting the classifier scaler. Evaluation windows stay unchanged.

This tests whether small changes in electrode position would help the model handle a new person. It avoids the unstable g01 reference used by our earlier alignment rule. It needs no extra recordings or new user's scoring labels. It could also make similar finger gestures harder to distinguish. We have not shown that electrode shift caused these errors.

If tried later, compare the updated pipeline with just this one change, using the same 22 people, calibration, features, classifier, seed, weights and folds. Check both modes and all people; use S2/g09/g12 to understand the result, not to pick a method just for them. This is still a proposal: no fix has been implemented or scored.

## How calibration would work during use

1. Record two practice repetitions of each of the 12 E1 gestures after fitting the electrodes.
2. Save ten channel RMS values from those recordings.
3. Divide the latest 200 ms window by those values, calculate the same 50 features, and predict every 150 ms with the trained model.
4. Recalibrate after moving or refitting the electrodes.

Calibration sets channel scales, not classifier parameters. DB1 simulates prompted calibration: repetitions 1–2 are spread throughout the recording, so later signals can affect earlier predictions. This is offline evaluation. Live control, gesture-change response and delay have not been tested. The current within-subject protocol instead fits RMS inside each training fold.

## Final-test rule

S23–S27 remain unused. Before opening them, freeze and commit the final code with `EXPECTED_SCORE.md`. Its estimate must use all scored test windows in subject cross-validation, including calibration windows. Report that separately from the Calibration score on repetitions 3–10.

For each training and final-test person, calculate RMS from unlabelled repetition-1–2 signals with `prepare_all_windows()`. Keep all windows and their original order. Train the final model on all S1–S22 windows. On S23–S27, fit only those allowed per-person RMS scales; never fit or choose a classifier, selector, model scaler, alignment rule or other setting. Use the supplied submission writer. Final scoring includes calibration windows, so it is not a pure Calibration number.

## Run details and files

From 2026-11-20, the notebook setup sets the forest classifier to `n_jobs=-1` (all available CPU cores), including wrapped imbalance models. Existing scores were produced before this execution change; no new scores are claimed. Rerun setup and the relevant track-definition cells to use it in an existing kernel.

We wrote down the settings before the later comparisons. Earlier tests stay in the log too; each new comparison adds to that history. #28 and #31 reused earlier predictions only after checking the data, features, code, settings and folds. Feature selection, class weighting and classifier scaling stayed inside training folds. None of the runs used S23–S27.

The recent runs used Python 3.12.1, NumPy 2.5.3, SciPy 1.18.1 and scikit-learn 1.9.1. #22–23 used Python 3.11.4, NumPy 2.4.6, SciPy 1.17.1 and scikit-learn 1.9.1. #24–25 also used the older local environment; its baseline differs slightly from #1. Compare each method with the reference from its own run.

| Test | Completed work |
|---|---|
| #8–10 | 345 model fits, 115 per setting |
| #11–13 | 345 model fits; window checks passed |
| #14–15 | 120 fits; 3 normalisation tests passed |
| #16–17 | 120 fits; 4 alignment tests passed |
| #18–19 | 120 fits; 4 no-RMS alignment tests passed |
| #20–21 | 120 fits; 4 relative-MAV tests passed; about 230 s per setting |
| #22–23 | 230 fits; 993 s without RMS, 1,834 s with RMS; about 47 minutes total on one CPU core |
| #24–25 | 60 fits in 5.1 minutes |
| #26–27 | 120 fits; 255 s current MNF, 253 s power-based; 5 MNF and 7 existing tests passed |
| #28–30 | 120 new classifier fits, 60 tree-selector fits, 60 L1-selector fits; 359 s tree, 558 s L1; all 120 selector training inputs checked |
| #31–32 | 60 new classifier fits in 212 s; all 60 training inputs checked |
| #33–34 | 230 new fits; 329 s balanced, 322 s no weights; all 230 training inputs checked; original S1–S10 within-subject predictions matched exactly |
| #35–38 | 460 new fits; all 460 training inputs checked; 27 EMG tests passed |
| #39–40 | 230 original fits, then 230 fits in a fresh IPython replay of notebook cells; every prediction matched. The original run also checked all training inputs. |

Runtimes for settings run together are not a controlled speed comparison. The JSON files contain the exact settings, subject/fold scores, feature masks where relevant, checks and source/data hashes. Recall is averaged equally across people unless labelled pooled.

All these files are under `outputs/emg_inspection/`:

| Test | Numbers and settings | Figures |
|---|---|---|
| RMS, ten subjects | `channel_normalisation_results.json` | `channel_normalisation.png` |
| RMS, 22 subjects | `channel_normalisation_s1_s22_results.json` | See the notebook |
| Alignment with RMS | `channel_alignment_results.json` | `channel_alignment.png` |
| Alignment without RMS | `channel_alignment_no_rms_results.json` | `channel_alignment_no_rms.png` |
| Relative MAV | `relative_mav_results.json` | `relative_mav_features.png` |
| MNF | `mnf_comparison_results.json` | `mnf_comparison.png` |
| Historical selection | `feature_selection_results.json` | `feature_selection_stability.png` |
| Top-25 selection | `feature_selection_top25_results.json`, `feature_selection_top25_predictions.npz` | `feature_selection_top25_scores.png`, `feature_selection_top25_stability.png` |
| Shifted training copies | `shift_training_results.json`, `shift_training_predictions.npz` | `shift_training_scores.png` |
| Shifted training copies, S1–S20 | `shift_training_s1_s20_results.json`, `shift_training_s1_s20_predictions.npz` | `shift_training_s1_s20_scores.png` |
| Correlations and weak shifts, S1–S10 | `correlation_weak_shifts_results.json`, `correlation_weak_shifts_predictions.npz` | `correlation_weak_shifts_scores.png` |
| Weak shifts, S1–S20 | `weak_shifts_s1_s20_results.json`, `weak_shifts_s1_s20_predictions.npz` | `weak_shifts_s1_s20_scores.png` |
| Weights, ten subjects | `class_imbalance_results.json` | `class_imbalance_counts.png`, `class_imbalance_recall.png` |
| Weights, 22 subjects | `class_imbalance_s1_s22_results.json` | `class_imbalance_s1_s22_counts.png`, `class_imbalance_s1_s22_recall.png` |
| Four imbalance options, updated protocol | `class_imbalance_four_options_results.json`; `class_imbalance_four_options_predictions.npz` | `class_imbalance_four_options.png`, `class_imbalance_four_options_recall.png` |
| S2 calibration inspection | `s2_calibration_check.json` | `s2_calibration_channels.png` |
| Two ring summaries | `ring_summary_results.json`, `ring_summary_predictions.npz`; optional original audit: `ring_summary_recorded_run_audit.json` | `ring_summary_comparison.png`, `ring_summary_details.png` |
| g09, g12 and g11 plots | `weak_gesture_plots.json` | `weak_gesture_channel_profiles.png`, `weak_gesture_time_rep1.png`, `weak_gesture_time_rep2.png` |
| Historical failure report | `failure_report_s1_s22.json` | `failure_confusion_s1_s22.png`, `failure_subjects_s1_s22.png` |

To rerun a test, open `notebooks/track_emg_ninapro.ipynb`, run setup and real-data loading, then that test's definition, data and comparison cells. Later sections reuse the normalisation and relative-MAV definitions; run the selected-settings cells too. You do not need to rerun all earlier model comparisons. `chosen_pipeline_cfg` is the current selected configuration on `current_track`. Use the new current-evaluation section; `feature_track` and the earlier cells reproduce historical comparisons.

## Who did what

| Iteration | Who | Modules / tasks owned | Reviewed by |
|---|---|---|---|
| 1 | Marissa | Real-data setup, signal inspection, baseline validation | |
| 1 | Barnus | Recording-selection fix, evaluation and smoke-test checks | |
| 1 | Haripriya | Baseline feature check (shape, finite values, stats, flat windows, redundancy, subject scale), feature documentation, fold-safe selection A/B | |
| 22–23 | Haripriya | S1–S22 RMS normalisation check (plan, notebook cells, run, logging); local `.venv` setup | |
| 24–25 | Haripriya | Onset transition-window test (plan, notebook cells, run, logging) | |
