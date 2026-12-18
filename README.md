# CSPC — Computer Science for Physics and Chemistry

My coursework repository for the course.
Each practical lives under `PW<n>/Lab <X>/`.

## Setup

Create and activate the environment for a given lab:

```bash
conda env create -f "PW<n>/Lab <X>/environment.yml"
conda activate cspc
```

Run the tests for a lab from inside its folder:

```bash
cd "PW<n>/Lab <X>"
pytest -v
```

---

## PW1 — Lab A: Reproducible Foundations

**What I built:**
- <one or two lines: the CSPC repo, the environment, the decay simulation, the tests>

**Speed comparison (loop vs NumPy):**

| version | time (s) |
|---------|----------|
| pure-Python loop | ... |
| NumPy (vectorised) | ... |

- Speed-up: **... × faster**

**Tests:** all passing? (yes / no)

**Conclusion:**
- <2–3 sentences: what worked, what you learned, any problems you hit and how you solved them>

---

<!-- Future sessions: add a new "## PW<n> — Lab <X>" section below. -->

## PW1 - Lab B

- **Data Analysis:** The observed decay data matches the exponential analytical law ($N(t) = N_0 e^{-\lambda t}$) very closely.
- **Workflow Automation:** A `Snakefile` was created to automatically execute `plot.py` and generate `figure.png` using Snakemake.


# CSPC Project
## PW2 -- Lab A Report

### Results
- **Mean Acceleration:** -8.58 m/s²
- **Standard Deviation (Noise):** 28.72
- **Maximum Recovery Difference:** 0.7846 m

### Why is acceleration so noisy while position looks smooth?
Differentiation acts as a high-pass filter that magnifies high-frequency noise present in the original measurements. Taking the derivative twice amplifies this noise significantly, making acceleration look very rough, even though the original position data appears visually smooth.

### Integration Result
Integrating the noisy acceleration back suppresses the noise (integration cancels out random variations) and successfully recovers the original position within less than a metre of accuracy (0.78 m).

## PW2 --- Lab B Report

### Optimization Methods Comparison (Part 2)
- **Easy Convex Function $f(x)$:** Gradient Descent, Newton's method, and SLSQP all converged smoothly to the global minimum at $x \approx 3.0000$.
- **Harder Landscape $g(x)$:** The starting point significantly affects the result. From $x_0 = 0$, Newton's method converges to a local stationary point ($x \approx 1.1389$), whereas SLSQP finds the minimum. Starting from different points highlights how local curvature and initial guesses impact optimization algorithms.

### Reaction Kinetics (Part 3)
- Fitted rate constant: $k \approx 0.25$ (or your calculated $k$ value).
- Generated plot: `kinetics.png`.

### Chemical Equilibrium (Part 4)
- Both Newton's method and SLSQP agree on the equilibrium extent $x \approx 0.66$.
- Equilibrium composition: $\text{H}_2 \approx 0.33\text{ mol}$, $\text{I}_2 \approx 0.33\text{ mol}$, and $\text{HI} \approx 1.33\text{ mol}$.
- Generated plot: `equilibrium.png`.

### Titration Equivalence Point (Part 5)
- Computed equivalence point: $V \approx 50.00\text{ mL}$ (where the slope $d(\text{pH})/dV$ peaks).
- Generated plot: `titration.png`.

## PW3 — Data, Distributions, Testing, and Causation Report

### Session 1: Normality Verdicts
- Analyzed the continuous variables (`age`, `chol`, `trestbps`, `thalach`) using histograms and the Shapiro-Wilk test.
- **Verdict:** According to the visual shape of the distributions and the Shapiro-Wilk p-values, the variables show deviations from a perfect normal distribution, requiring careful consideration for statistical testing.

### Session 2: Heart Disease Analysis
- **Heart-rate comparison:** A t-test was conducted to compare the maximum heart rate (`thalach`) between healthy patients (target=0) and those with heart disease (target=1). 
- **Conclusion:** There is a statistically significant difference between the two groups. The plotted data with error bars confirms this difference.
- **Age and Heart Rate Relationship:** The Pearson correlation between age and maximum heart rate is **-0.394**. This negative correlation indicates that they move in opposite directions: as age increases, the maximum heart rate generally decreases.

### Session 2: Chemical Exposure Mystery (Correlation vs. Causation)
- **Naive Analysis:** At face value, Cadmium appeared to be the primary driver of malignancy with a very high correlation (**0.880**), while Benzene had a much lower correlation (**0.385**).
- **Accounting for the Confounding Variable:** When restricting the dataset to a specific group where the `pollution_index` was similar (between 40 and 60), the association completely flipped. The correlation for Benzene jumped to **0.702**, while the correlation for Cadmium dropped significantly to **0.316**.
- **Final Conclusion:** **Benzene** is the actual chemical driving the malignancy. Cadmium only looked guilty in the naive analysis because of the hidden confounding variable (`pollution_index`).

# PW4 — Concrete strength (Session A) and wine data (Session B)

Everything is run by Snakemake from inside `PW4/`:

```bash
cd PW4
snakemake --cores 1      # fetch -> session_a -> session_b
```

Files: `fetch_concrete.py` (downloads UCI dataset 165 to `data/concrete.csv`), `sessionA.py`, `sessionB.py`, `Snakefile`, `results/` (figures and tables).

---

## Session A — Concrete compressive strength

Data: 1030 mixes, 8 inputs (cement, slag, ash, water, superplasticizer, coarse and fine aggregate, age) and the target `strength` (MPa).

### A2. Cleaning and first look
No missing values; **25 duplicate rows** were removed, leaving **1005 rows**. Strength rises with cement and with age (age on a log axis).

![scatter](results/A2_scatter.png)

### A3. Split
80 % train (804) / 20 % test (201), `random_state=42`. The test set is never used for fitting; it estimates performance on new mixes.

### A4. Linear regression

| train RMSE | test RMSE | test MAE | train R² | train adj. R² | test R² |
|---|---|---|---|---|---|
| 10.00 | 11.19 | 8.90 | 0.610 | 0.606 | 0.580 |

Positive coefficients for cement, slag, ash, superplasticizer and age; negative for water (more water, weaker concrete).
Train and test are close, so there is no overfitting: the model is too simple (underfitting).

![residuals](results/A4_residuals.png)

The residuals are not random noise: they are negative for young concrete (3–7 days), positive around 14–100 days and negative again at 365 days. Strength grows with age but saturates, which a straight line in `age` cannot follow.

### A5. Polynomial regression

| degree | p | train RMSE | test RMSE | train R² | train adj. R² | test R² |
|---|---|---|---|---|---|---|
| 1 | 8 | 10.00 | 11.19 | 0.610 | 0.606 | 0.580 |
| 2 | 44 | 6.99 | 8.31 | 0.809 | 0.798 | 0.769 |
| 3 | 164 | 4.40 | 5.96 | 0.925 | 0.905 | 0.881 |
| 4 | 494 | 2.15 | 98.94 | 0.982 | 0.953 | −31.8 |

Degree 3 is the best: the test error keeps falling up to degree 3. At degree 4 there are 494 features for only 804 training points; train R² looks excellent (0.98) but test R² collapses to −31.8: **overfitting**. Train R² alone always improves with complexity, so it cannot choose the model; the test set can.

### A6. Classification: strong concrete (strength ≥ 40 MPa)
Classes: 64 % weak / 36 % strong (so accuracy alone must be compared with the 64 % baseline). Split is stratified.

**KNN** (standardised features)

| K | 1 | 3 | 5 | 7 | 15 | 25 | 51 | 101 |
|---|---|---|---|---|---|---|---|---|
| train acc | 0.998 | 0.934 | 0.907 | 0.893 | 0.848 | 0.841 | 0.805 | 0.757 |
| test acc | 0.831 | 0.801 | 0.816 | **0.836** | 0.826 | 0.806 | 0.781 | 0.736 |

![knn](results/A6_knn_sweep.png)

K = 1 memorises the training set (train 0.998, test 0.831); very large K is too smooth and underfits. **K = 7** has the best test accuracy. Without the scaler, K = 7 gives 0.821 instead of 0.836, because distances are dominated by features with large numbers (kg/m³) unless they are standardised. Over 5 different splits the test accuracy is 0.823 ± 0.019, so differences of about 0.02 between models are within noise.

**Decision tree** (entropy)

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 8 | none |
|---|---|---|---|---|---|---|---|---|
| leaves | 2 | 4 | 8 | 16 | 26 | 38 | 61 | 80 |
| train acc | 0.755 | 0.755 | 0.840 | 0.869 | 0.889 | 0.930 | 0.973 | 0.998 |
| test acc | 0.701 | 0.701 | 0.796 | 0.826 | **0.846** | 0.841 | 0.856 | 0.881 |

![tree](results/A6_tree_sweep.png)

Train accuracy rises to 1.0 as the tree grows, while the gap train − test widens (0.04 at depth 5, 0.12 at depth 8, 0.12 without limit). **Depth 5** was chosen as a compromise: small gap and an interpretable tree. The top split is `age ≤ 42 days`, then cement and superplasticizer, which matches the physics (hydration needs time and cement).

### A7. Metrics (test set, 201 samples)

| model | TP | FP | FN | TN | accuracy | precision | recall | F1 |
|---|---|---|---|---|---|---|---|---|
| KNN (K=7, t=0.5) | 54 | 15 | 18 | 114 | 0.836 | 0.783 | 0.750 | 0.766 |
| Tree (depth 5) | 58 | 17 | 14 | 112 | 0.846 | 0.773 | 0.806 | 0.789 |

Both models are similar; the tree finds more strong concrete (recall 0.81) at a slightly lower precision.

**Threshold for KNN** (probability of "strong"):

| t | 0.3 | 0.5 | 0.7 | 0.9 |
|---|---|---|---|---|
| precision | 0.726 | 0.783 | 0.780 | 0.947 |
| recall | 0.847 | 0.750 | 0.542 | 0.250 |
| F1 | 0.782 | 0.766 | 0.639 | 0.396 |

A low threshold finds more strong concrete (high recall, more false alarms); a high threshold is cautious (precision 0.95 but recall only 0.25). If calling weak concrete "strong" is dangerous (a structural use), a high threshold is preferable; for a screening step a low one. t = 0.5 is kept as the balanced default.

### A8. Feature importance
Standardised coefficients (MPa per standard deviation), tree importance and permutation importance (drop in F1):

| | std. coef | tree | perm. KNN | perm. tree |
|---|---|---|---|---|
| cement | 12.12 | 0.253 | 0.165 | 0.170 |
| slag | 8.44 | 0.036 | 0.055 | 0.009 |
| ash | 5.44 | 0.037 | 0.016 | 0.000 |
| water | −2.83 | 0.095 | 0.068 | 0.012 |
| superplasticizer | 1.97 | 0.164 | 0.066 | 0.188 |
| coarse agg. | 1.20 | 0.011 | 0.038 | 0.002 |
| fine agg. | 1.67 | 0.091 | 0.081 | 0.072 |
| age | 6.89 | 0.313 | 0.176 | 0.165 |

![importance](results/A8_importance.png)

Raw coefficients (superplasticizer 0.33 vs cement 0.12 per kg/m³) are misleading because the units differ; standardised ones are comparable. **Cement and age** are the most important in every method. Superplasticizer looks small in the linear model but is important for the tree (non-linear effect). The raw coefficients cannot be compared with each other, the standardised ones can.

### Bonus: physics-based features
Using log(age) in the linear model raises test R² from 0.580 to **0.804**, and adding the water/binder ratio gives **0.806**: a better feature beats a more complex model (degree 3 needed 164 features for 0.881).

---

## Session B — Wine data (PCA and K-Means)

Data: 178 wines, 13 chemical measurements, 3 cultivars (hidden from the algorithms until B6).

### B2. PCA without scaling
PC1 explains **99.8 %** of the variance and is almost only `proline` (loading 0.9998). Proline has std 315 against 0.12–14 for the others, so PCA just reports the feature with the largest numbers.

### B3. Scale, then PCA

![scree](results/B3_scree.png)

| component | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| explained variance | 36.2 % | 19.2 % | 11.1 % | 7.1 % | 6.6 % |

PC1+PC2 keep **55.4 %**; **8 components** are needed for 90 %. PC1 is mainly flavanoids, total phenols and OD280 (positive) against non-flavanoid phenols and malic acid (negative); PC2 is mainly colour intensity, alcohol and proline.

![pc scatter](results/B3_pc_scatter.png)

The PC1–PC2 plane already shows three groups.

### B4. K-Means
With `n_init=1` the inertia for k = 3 depends on the random seed (1277.9 to 1282.5): K-Means can get stuck in a local minimum, so `n_init=10` is used. Inertia for k = 1…10:
2314, 1659, 1278, 1181, 1110, 1045, 996, 945, 913, 865.

![elbow](results/B4_elbow.png)

The curve bends at **k = 3**, after which it decreases slowly. Inertia always decreases with k, so it alone cannot choose k.

### B5. Clusters (k = 3)
Cluster sizes 65 / 51 / 62.

![clusters](results/B5_clusters.png)

Cluster centres (real units): cluster 2 has the most alcohol (13.7), flavanoids (3.0) and proline (1100); cluster 1 has the most colour intensity (7.2) and malic acid (3.3) and the lowest flavanoids (0.8); cluster 0 is in between with low colour intensity (3.0).

### B6. Comparison with the true cultivars

| clustering on | agreement with cultivar |
|---|---|
| scaled data (13 features) | **96.6 %** |
| raw data | 70.2 % |
| PC1–PC2 of scaled data | **96.6 %** |

Without scaling, K-Means is dominated by proline and finds only 70 %. Scaling matters for K-Means for the same reason as for PCA: both use distances/variances. Two components (55 % of the variance) are enough to recover the same 96.6 %: the information needed to separate the cultivars is in the first two components, even if the rest of the variance is not.

### Bonus: what do labels buy you?
Supervised KNN (K = 5) reaches 0.933 test accuracy with all 13 features and also with only 2 PCA components.

---

## Snakemake
`Snakefile` with rules `fetch` (data), `session_a` (needs `data/concrete.csv` and `sessionA.py`, produces `results/A_metrics.csv`), `session_b` (needs `sessionB.py`, produces `results/B_agreement.csv`) and `all`. Snakemake reruns only the rules whose inputs or scripts changed.

## PW5 — Signal processing: where was the earthquake, and how strong?

Two seismograms (A and B; channels Z, N, E; 100 Hz) are analysed with one function, `analyse(csv_file)`.

PW5/
- data/seismogram_A.csv, seismogram_B.csv: input records
- analyse.py: band-pass 0.5–10 Hz, envelope (0.5 s), tP, tS, R, origin time, PGV, M. Writes results/events.csv
- report.py: reads events.csv, writes results/report.txt
- make_figures.py: all figures for the PW5 README
- Snakefile: rules `analyse`, `report`, `all`
- figures/, results/, README.md (figures + answers to all "why" questions)

Run: `cd PW5 && snakemake --cores 1`

| Earthquake | tP (s) | tS (s) | R (km) | PGV (cm/s) | M |
|---|---|---|---|---|---|
| A | 108.42 | 144.08 | 306 | 1.51 | 6.7 |
| B | 84.25 | 102.43 | 156 | 0.57 | 5.4 |

B was closer, A was stronger. The bonus (phone seismometer) was not done.
