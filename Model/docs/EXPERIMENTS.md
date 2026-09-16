# Experiment log

Running record of what has been tested against the supervised regime labels,
why each test was run, and what it showed. Newest entries at the bottom.

The purpose of this file is to keep negative results. Most of what follows is
a record of the model **failing** to beat chance, and that record is the point:
without it, the same dead ends get re-explored, and a later result that does
work has nothing to be measured against.

## Ground rules

Every experiment below obeys the same constraints. Deviations are called out
explicitly in the entry.

- **Features are alternative data only.** No asset price ever enters the
  feature matrix. Enforced as a directory boundary (`features/` vs `labels/`).
- **Labels are realized prices only,** describing the week *after* the
  features. The forward shift is applied in exactly one place
  (`labels/build_regime_labels.py`) so it cannot be applied twice or zero times.
- **Splits are time-ordered, never random.** The last 20% of weeks,
  chronologically, are held out. A random split would leak future weeks into
  training on data this autocorrelated.
- **Every run includes a permutation test** — the same model fit to shuffled
  labels. If the shuffled score is not near chance, the result is an artifact
  of model capacity, not signal.
- **Baselines are reported alongside every score:** majority class, stratified
  random, and persistence (predict last week's label). Persistence is the one
  that matters; these labels are strongly autocorrelated.

## Data under test

| | |
|---|---|
| Labelled weeks | 621 (2014-09-21 → 2026-08-09) |
| Weeks with usable feature coverage | 621 → 621 labelled, ~496 train / 125 test at 5-class |
| Raw features | 35 (derived variants excluded — see Experiment 2) |
| Feature coverage floor | 40% non-null over the labelled span |

Label distribution (5-class, 40/60 quantile cuts):

| Regime | Weeks |
|---|---:|
| baseline | 227 |
| confident_differentiated | 111 |
| panic_crisis | 104 |
| anxious_active | 91 |
| complacent_herding | 88 |

---

## Experiment 1 — 5-class supervised regime model

**Why:** First test of the new target function. The earlier model was
unsupervised (KMeans over mood features); this replaces it with direct
supervised prediction of next week's regime quadrant.

**Setup:** XGBoost `multi:softprob`, `n_estimators=300, max_depth=3,
learning_rate=0.05, subsample=0.8, colsample_bytree=0.8`, inverse-frequency
class weights computed on the train split only.

**Result:** Train macro-F1 = **1.000**. Test macro-F1 at chance.

**Diagnosis — the model was broken, not the data.** The permutation test was
decisive: fit to *shuffled* labels, the model still reached ~1.0 on train. With
5 classes, 300 estimators builds 300 × 5 = **1500 trees for 496 training rows**,
and `min_child_weight=1` let leaves memorize individual weeks.

This is why the permutation test runs on every experiment now. Without it, the
perfect train score reads as a promising model rather than a capacity artifact.

**Conclusion:** No conclusion about signal — the instrument was miscalibrated.
Superseded by Experiment 2.

---

## Experiment 2 — regularize, drop derived features, split the axes

**Why:** Three changes, each addressing a specific flaw in Experiment 1.

1. **Regularize hard.** `n_estimators=100, max_depth=2, min_child_weight=15,
   reg_lambda=5.0, gamma=0.5`. Sized so leaves cannot isolate single weeks.
2. **Drop derived features.** The matrix had grown to 148 columns through
   rolling means, deltas, and z-score variants of the same 35 underlying
   signals. Those variants are near-collinear with their parents and inflate
   the apparent feature count without adding information; 35 raw features is
   the defensible number.
3. **Probe each axis separately** (`model/axis_probe.py`). The 5-class task
   confounds two questions. Atwater's axes are meant to be independent, so
   *certainty* and *control* are posed as separate binary problems — high vs
   low, middle bucket discarded. A binary task has more data per class and a
   clean 0.5 chance line, so a weak effect is far easier to see.

**Result:** Both axes at chance. Critically, the permutation test now behaves —
shuffled-label scores sit near chance, confirming the capacity problem from
Experiment 1 is fixed.

**Conclusion:** Overfitting is ruled out as *the* explanation. The model is now
honest and finds nothing. That is a real negative result, not a broken one.

---

## Experiment 3 — threshold extremity sweep

**Why:** The 40/60 quantile cuts define "high" and "low" against a nearly
median split, so the two classes sit close together in score space and the
boundary is mostly noise. If mood signal exists at all, it should be strongest
where market behavior is most extreme — real panic, real euphoria. Tightening
the quantile cuts tests directly whether signal lives in the tails.

Implemented by thresholding the continuous `{axis}_score` inside
`load_axis_data()` rather than regenerating the label file, so the sweep does
not disturb the canonical labels.

**Setup:** Quantile pairs (0.40, 0.60), (0.30, 0.70), (0.20, 0.80),
(0.10, 0.90). Note the tradeoff being made: tighter cuts separate the classes
better but discard the middle, so the test set shrinks from 100 weeks to 25.

**Result:**

| Task | n_test | macro-F1 | permuted F1 | AUC | best baseline |
|---|---:|---:|---:|---:|---:|
| confidence 40/60 | 100 | 0.470 | 0.533 | 0.479 | 0.519 |
| confidence 30/70 | 75 | 0.507 | 0.434 | 0.567 | 0.528 |
| confidence 20/80 | 50 | 0.436 | 0.442 | 0.538 | 0.609 |
| confidence 10/90 | 25 | 0.265 | 0.265 | 0.500 | 0.653 |
| control 40/60 | 100 | 0.364 | 0.467 | 0.559 | 0.721 |
| control 30/70 | 75 | 0.248 | 0.363 | **0.647** | 0.775 |
| control 20/80 | 50 | 0.219 | 0.432 | **0.648** | 0.762 |
| control 10/90 | 25 | 0.265 | 0.265 | 0.500 | 0.826 |
| 5-class regime | 125 | 0.159 | 0.113 | — | 0.206 |

Control AUC rises monotonically with extremity through 20/80 — 0.559 → 0.647 →
0.648 — which is the shape you would expect if signal lives in the tails.
Confidence shows nothing at any threshold.

**Conclusion:** Promising enough to require a significance test rather than an
eyeball. That is Experiment 4.

---

## Experiment 4 — bootstrap CI and permutation significance on the sweep

**Why:** An AUC of 0.647 on 75 test weeks is well inside the range that noise
produces. Before treating the control-axis trend as real, it needs a confidence
interval and a p-value against the null of no signal.

**Setup:** Bootstrap resampling of the test set for the 95% CI; permutation
null (refit on shuffled labels, many draws) for `p(AUC > 0.5)`.

**Result:**

| Task | n_test | AUC | 95% CI | p | permuted AUC mean |
|---|---:|---:|---|---:|---:|
| confidence 40/60 | 100 | 0.479 | [0.363, 0.594] | 0.655 | 0.501 |
| confidence 30/70 | 75 | 0.567 | [0.426, 0.701] | 0.167 | 0.502 |
| confidence 20/80 | 50 | 0.538 | [0.358, 0.713] | 0.334 | 0.499 |
| confidence 10/90 | 25 | 0.500 | [0.500, 0.500] | 1.000 | 0.500 |
| control 40/60 | 100 | 0.559 | [0.448, 0.676] | 0.160 | 0.499 |
| control 30/70 | 75 | 0.647 | [0.505, 0.779] | **0.024** | 0.501 |
| control 20/80 | 50 | 0.648 | [0.452, 0.826] | **0.048** | 0.499 |
| control 10/90 | 25 | 0.500 | [0.500, 0.500] | 1.000 | 0.500 |

**Conclusion: the control-axis result does not hold up.** Three reasons, any
one of which would be enough:

1. **Multiple comparisons.** Eight thresholds were tested. A Bonferroni-
   corrected threshold is 0.05/8 ≈ 0.006; neither p = 0.024 nor p = 0.048 meets
   it. Finding one or two nominally-significant cells out of eight is what
   chance produces.
2. **The intervals reach chance.** Control 20/80's CI is [0.452, 0.826] — it
   *includes* 0.5 outright. Control 30/70's lower bound is 0.505, which clears
   0.5 by a margin smaller than the resampling granularity.
3. **Macro-F1 contradicts AUC.** At the two "significant" cells, macro-F1 is
   0.248 and 0.219 against persistence baselines of 0.775 and 0.762. Worse, at
   30/70 the model trained on **shuffled** labels scored *higher* F1 (0.363)
   than the model trained on real ones. A genuine effect does not look like
   that. AUC measures ranking; F1 measures decisions. Here the ranking is
   marginally informative at best and the decisions are actively bad.

The 10/90 rows are degenerate and carry no information: 25 test weeks, the
model predicts a single class, AUC is exactly 0.500 with a zero-width CI, and
the permuted score is identical.

**The binding constraint is now visible: test sets are too small to detect a
modest effect.** At n = 50, an AUC of 0.65 is indistinguishable from noise.
Extremity improves class separation and shrinks the sample, and those two
forces cancel. Further threshold tuning cannot resolve this — it is the wrong
knob.

---

## Standing observations

- **Persistence is a hard baseline and gets harder as thresholds tighten**
  (0.721 → 0.775 → 0.762 → 0.826 on control). The labels are strongly
  autocorrelated, so "same as last week" is genuinely good. Any model claiming
  value must beat persistence, not majority class.
  **Correction (logged with Experiment 5):** for the axis-probe tasks this is
  not *one-week* persistence. The middle band is dropped, so "previous label"
  means the previous *retained* week, and those can be far apart — at 20/80
  cut-points 49% of the pairs span more than 7 days, up to 126. Since extremes
  cluster into multi-month episodes, that inflates the figure. It is still the
  right naive competitor for that filtered task, but it was mislabelled as
  weekly persistence. The Experiment 5 `shift`/`direction` targets drop no
  rows, so their persistence baselines are literal.
- **AUC and macro-F1 disagreeing is a warning sign,** not a result to report
  selectively. Where they diverge here, F1 is the one consistent with the
  permutation test.
- **Control looks more predictable than confidence** across every experiment
  so far. Weak evidence, but it is the one direction that has been consistent.
  **Experiment 5 explains this and removes it as evidence for the thesis:**
  control's advantage is its own autocorrelation, not consumer mood.
- **A balanced binary task does not guarantee chance = 0.500.** See
  Experiment 5. Whenever the target is built by differencing a series that also
  supplies an input, derive the null empirically.

## Next

- **Monthly forward horizon.** Still the preferred next test, and Experiment 5
  strengthens the case: confidence's weekly score is near-white-noise
  (autocorr 0.097), so there may be nothing at weekly cadence for any feature
  set to find. A longer horizon does not shrink the sample the way extremity
  did, and it tests a more plausible mechanism than mood moving prices within
  five trading days. Must be evaluated against an iid-noise null.
- **Walk-forward validation** to expand effective test size, if a horizon
  change produces anything worth measuring precisely.
- Not planned: further threshold tuning (Experiment 4), and no weekly
  `direction`/`shift` variant without the noise null attached (Experiment 5).


---

## Experiment 5 — regime-shift detection with a persistence ablation

**Why:** Two motivations, one of them a correction to how earlier results were
read.

The first is the framing question: rather than "what regime is next week?",
ask "does next week *break* from this one?" — and give the model last week's
realized state explicitly, so the alternative data is asked only to explain
what persistence cannot.

The second is a confound found while designing it. Measuring the axes'
week-over-week autocorrelation:

| Axis | autocorr(1) | bucket change rate |
|---|---:|---:|
| confidence | **0.097** (≈ white noise) | 63.8% |
| control | **0.487** (genuine memory) | 43.8% |

Control has looked like the more predictable axis in every experiment. It is
also intrinsically more predictable *from its own past*. Many alt features are
rolling means and trends, so an alt-only model can rediscover that
autocorrelation indirectly and score above chance with no consumer-mood signal
involved. Every prior control-axis result is ambiguous for this reason.

**On the feature/label boundary.** Last week's state is *not* lookahead: the
label for week t covers returns over (t, t+1w], so week t−1's label covers
(t−1, t] and is realized before week t's features are observable. It is
price-derived nonetheless, so it stays out of `features/` and out of
`feature_matrix.csv`, enters only in `model/regime_features.load_shift_data`,
and every column carries a `state_` prefix so it cannot be mistaken for
alternative data in an importance table.

**Setup:** Three feature sets — `state` (4 lagged columns), `alt` (the same 35
as before), `both` — crossed with three targets:

- `level` — this week's high/low bucket, reproducing Experiment 3 so the
  ablation is directly comparable (495 weeks).
- `shift` — |Δscore| above its median. The regime-break detector (620 weeks).
- `direction` — sign of Δscore (620 weeks).

Same split, model params, baselines and permutation test as Experiments 3–4.
Note the sample: 620 weeks vs 495, with classes balanced by construction. This
is the first formulation in the sequence that *adds* statistical power rather
than trading it away.

### The methodological finding: chance is not 0.500

The first run looked spectacular — `confidence direction [state]` at AUC 0.781,
`control level [both]` at 0.761, on tasks whose balanced classes seemed to put
chance at 0.500.

It is an artifact. `shift` and `direction` are built from score_t − score_{t−1},
and the state features contain score_{t−1}. The shared term makes the target
partly a deterministic function of the input no matter what the series
contains: if score_t is pure noise, sign(score_t − score_{t−1}) is largely
sign(−score_{t−1}), so the previous level predicts direction **arithmetically**.

Refitting the state-only model on iid Gaussian series of identical length and
split (20 draws, `shift_probe.noise_null_auc`) gives the AUC attainable with
zero information:

| Target | zero-information null AUC |
|---|---:|
| direction | **0.818** |
| shift | **0.645** |
| level | 0.481 (undifferenced — genuinely ≈ chance) |

An AUC of 0.78 on `direction` is therefore performing *worse than nothing*.
Reported against 0.500 it would have been a false positive with a +0.28 margin
and a plausible economic story about mean reversion attached. This null is now
computed on every run and printed as its own table; the verdict logic checks
against it before anything else.

### Results

AUC, against the correct null:

| Task | state | alt | both | null | both − null | both − state |
|---|---:|---:|---:|---:|---:|---:|
| confidence level | 0.414 | 0.479 | 0.479 | 0.481 | −0.002 | +0.065 |
| confidence shift | 0.680 | 0.519 | 0.647 | 0.645 | +0.002 | −0.033 |
| confidence direction | 0.781 | 0.572 | 0.767 | 0.818 | −0.052 | −0.014 |
| control level | 0.750 | 0.559 | **0.761** | 0.481 | **+0.280** | +0.011 |
| control shift | 0.633 | 0.570 | 0.617 | 0.645 | −0.027 | −0.016 |
| control direction | 0.710 | 0.623 | 0.752 | 0.818 | −0.067 | +0.042 |

**Conclusions:**

1. **Only `control level` clears its null**, by a wide margin (+0.280). But
   `state` alone gets 0.750 of that and `both` reaches 0.761 — a lift of
   **+0.011**. Persistence explains essentially all of it. Alt data contributes
   roughly one AUC point on top of knowing last week's control level.
2. **Experiment 3's control result is explained.** Alt-only scores 0.559 on
   exactly this task, while last week's control bucket alone scores 0.750. The
   earlier "signal" was a weak, indirect reconstruction of autocorrelation the
   state term supplies directly and far better. This retires the one
   above-chance finding in the log.
3. **Every `shift` and `direction` cell is at or below its null.** Nothing —
   state, alt, or both — beats arithmetic on the differenced targets.
4. **Confidence remains dead** on every target and every feature set, now
   including when handed its own history.

Feature importance on the `both` models corroborates: state columns absorb
26.5% of total gain on `control level` from only 4 of 39 columns (≈6.6× their
share by count), led by `state_prev_bucket` (0.150) and `state_prev_score`
(0.098). The highest-gain alt columns — `gdelt_bq_volume`, `days_on_chart_mean`
— sit at a third of that, and no alt column stands out enough to suggest a
mechanism.

**Assessment.** The regime-shift framing was the right experiment and gave a
clear answer, but the answer is negative on both counts: alternative data adds
almost nothing over persistence on the one task with real structure, and the
regime-break targets have no learnable signal at weekly cadence at all. The
lasting output is the noise-null methodology — without it this run would have
been logged as the project's first strong positive result.

---

## Experiment 6 — tuned XGBoost under a leakage-safe time-aware protocol

**Why:** Experiments 1–5 used fixed hyperparameters and a single 80/20 split.
That leaves an obvious objection open — maybe the configuration was simply
wrong. This tunes properly, but tuning is where time-series leakage usually
enters (a random K-fold search trains on 2026 and validates on 2018), so the
protocol is built to make that impossible: `model/tscv_workflow.py`.

**Protocol:** chronological holdout (earliest 80% development, latest 20%
untouched test, 1-row embargo between them); `TimeSeriesSplit(n_splits=5,
gap=1)` on development data only; coverage-based feature selection, class
weights and the decision threshold all fitted per training fold; staged search
over the 1,458-point grid (~115 configurations, ~580 fits per task);
selection on mean CV score alone; one single test evaluation.

The embargo defaults to 1 row because week t's label covers (t, t+1w] —
verified as `label_week_ending == week_ending + 7` for all 621 rows — so a
training row's label period overlaps the next row's feature timestamp. Label
windows do not overlap each other, so one row is sufficient.

**Results** — development CV (used for tuning) vs the untouched test:

| Task | metric | CV mean ± sd | test | best baseline (test) | permutation p |
|---|---|---|---:|---:|---:|
| control | ROC AUC | 0.568 ± 0.100 | 0.536 | 0.588 (stratified) | 0.300 |
| confidence | ROC AUC | 0.565 ± 0.050 | 0.569 | 0.580 (logistic) | 0.140 |
| regime | macro-F1 | 0.189 ± 0.043 | 0.135 | 0.210 (persistence) | 0.900 |

Baselines (majority, stratified, L2 logistic in a per-fold pipeline, shallow
tree, persistence) ran on identical splits. **XGBoost does not beat them on
the test period for any task.** On `regime` it loses to every baseline, and
90% of models fit on shuffled labels scored higher.

Expanding vs rolling (`max_train_size=200`) windows were compared on
development data: expanding was equal or better on all three tasks
(0.568/0.565/0.189 vs 0.542/0.562/0.173).

**A methodological note worth keeping.** The first version of the permutation
check used a single shuffled fit, and it produced nonsense in both directions
— control's lone draw scored 0.596 against the real model's 0.536, while
confidence's 20-draw null gave 0/20 and an apparent p < 0.05. Widening
confidence's null to 200 draws moved it to **p = 0.140**. On ~100 test rows a
single shuffled fit lands anywhere in roughly [0.32, 0.65], so any permutation
result from few draws is uninterpretable. The check now builds a full null
distribution and reports an empirical p-value; `--permutation-draws` controls
the count and 20 is too few to resolve anything near 0.05.

**Conclusion.** Hyperparameters were not the problem. Under a protocol
specifically built to prevent optimistic bias, all three tasks are at chance
on the untouched test period, and none beats a naive baseline. This closes the
"maybe it was undertuned" explanation.

---

## Experiment 7 — separating the axes, and what a correct null does to the evidence

**Why.** Two proposed design changes prompted an evidence check before any
building: (a) train the two axes separately instead of predicting the crossed
5-class regime, and (b) predict the continuous axis scores instead of
thresholded buckets. Both are cheap — `confidence_score` and `control_score`
already exist in `build_regime_labels.py` and are discarded by `_bucket()` —
so the question was not "is this feasible" but "does the evidence support
spending time on it."

**Setup.** Univariate Spearman association between each of the 35 feature
columns and each continuous axis score, over the 621 labelled weeks. The
strongest |rho| across all 35 is the test statistic, so multiple testing is
built into the statistic rather than corrected afterwards.

### The methodological finding: shuffling is the wrong null for smooth series

A plain label shuffle destroys serial dependence, and both sides here are
serially dependent — the Google Trends composites drift slowly and
`control_score` is a rolling z-score with lag-1 autocorrelation 0.487. Two
smooth series routinely correlate when causally unrelated (spurious
regression), and a shuffled null cannot see that because it flattens the
target's autocorrelation to zero. The standard p-value additionally assumes
621 independent observations, which a smooth series does not provide.

The null used instead is a **circular shift**: rotate the target forward by a
random offset and wrap the tail to the front. Any true alignment with the
features is destroyed while the target's own autocorrelation function is
preserved exactly. 2,000 draws.

The consequence is large and it changes conclusions:

| axis | autocorr | AR(1) R² | strongest \|rho\| | null median | p |
|---|---:|---:|---:|---:|---:|
| confidence | 0.097 | 0.009 | 0.175 (`gdelt_avg_tone`) | 0.102 | **0.002** |
| control | 0.487 | 0.237 | 0.291 (`peak_rank_mean`) | 0.273 | **0.333** |

Control's *larger* correlation is worth nothing: 0.273 is what a typical
random rotation produces, because the smoother target generates bigger
spurious correlations. **The same nominal correlation means different things
on the two axes**, which is on its own sufficient reason not to train them
against one shared scoring rule. Any future control-axis result tested against
a plain shuffle should be treated as unsupported.

Related, and the reason control needs its own baseline: an AR(1) on
`control_score` explains **23.7%** of its variance (the AR(1) R² is just the
squared autocorrelation). A regression reporting R² ~= 0.20 against the
unconditional mean has therefore *lost to a one-line formula*. Control must be
scored as incremental R² over persistence; confidence, whose AR(1) gets 0.9%,
can be scored against the mean honestly.

### A data bug found while checking robustness

`streams_sum` — one of two features carrying the confidence association — had
weekly coverage of 21/52 in 2023 and 9/52 in 2024, with the 2024 mean at 53.2M
against 32-38M elsewhere. Both defects sat inside the test window of every
evaluation in Experiments 1-6.

Cause was ours, not the data's. `features/spotify_merge.py` de-duplicated
overlapping rows **row-wise** on (snapshot_date, region, rank), keeping one
whole row on the stated rationale that "the richer source wins." Measured over
the 27,799 overlapping historical/Kaggle keys, the sources are *complementary*
rather than ranked: Kaggle exclusively carries streams/days_on_chart/peak_rank
(100% each), the historical dump exclusively carries
popularity/explicit/duration_ms (100%) and album_name (78%). Whichever row
won, the other's exclusive columns were discarded. Fixed by coalescing
column-wise (`groupby(key).first()` skips nulls), which recovered 143,294
cells with zero cells lost and no change in row count.

The repair did **not** rescue the finding, and did not damage it either:
`gdelt_avg_tone` p went 0.004 -> 0.002, and `streams_sum` rho moved only
-0.155 -> -0.150 despite its test-window coverage roughly tripling. Its weak
association is therefore not a coverage artifact.

Residual, now visible on complete data: 2024 still averages 47.8M weekly
streams against 32-38M in every other year. `streams_sum` is a raw level with
secular growth (Spotify's user base) plus a 2024 spike — not a sentiment
signal. It should be a growth rate or rolling z-score, not a raw sum.

### The in-sample result does not survive out-of-sample

Expanding-window CV on the confidence axis, 5 folds, gap = 1, imputation and
standardization fitted per training fold, R² measured against the training
fold's mean. Post-repair figures:

| model | OOS R² |
|---|---:|
| all 35 features | −0.070 |
| fold-local top-1 by train \|rho\| | −0.017 |
| fold-local top-2 | −0.025 |
| fold-local top-3 | −0.043 |
| fold-local top-10 | −0.046 |
| fold-local top-20 | −0.010 |
| `gdelt_avg_tone` alone (fixed, chosen on the full sample) | +0.022 |
| `gdelt_avg_tone` + `streams_sum` (same) | +0.033 |

**Every honest configuration is negative.** The two positive rows exist only
because the features were chosen after inspecting full-sample correlations —
selection leakage through the analyst, not the code. When selection happens
inside each fold on training data alone, it fails at every size, because at a
2-3% effect the selection step is noisier than the effect being selected on.

**Conclusion.** Both proposed changes are supported, but neither is an unlock.
Separating the axes is *necessary* — they have opposite statistical character
(0.9% vs 23.7% self-predictability) and cannot share a null, and crossing a
weak signal with a noise axis multiplies rather than averages them. Dropping
the buckets is worth doing but modest: measured on the two associated
features, bucketing retains 84-90% of the rank association, equivalent to
losing 20-30% of the sample.

The substantive finding is the gap between the two halves of this experiment.
In-sample, the confidence association is real (p = 0.002, robust to a data
repair that tripled one feature's coverage). Out-of-sample, it is not
extractable by any pipeline that has to discover which features matter. Those
are not contradictory: "detectable" and "exploitable" are different claims at
this sample size. The one design not yet ruled out is to abandon data-driven
feature selection — commit to a small, theory-named feature set in advance and
evaluate it on weeks that do not yet exist, which the daily collection routine
supplies at 52 per year.
