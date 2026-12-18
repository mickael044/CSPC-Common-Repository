# PW5 — Where was the earthquake, and how strong?

Run everything: `conda activate cspc && snakemake --cores 1` (figures: `python make_figures.py`).
Constants: vP = 6.2 km/s, vS = 3.6 km/s. Band-pass 0.5–10 Hz, envelope window 0.5 s.

## Results

| Earthquake | tP (s) | tS (s) | R (km) | origin (s) | PGV (cm/s) | M |
|---|---|---|---|---|---|---|
| A | 108.42 | 144.08 | 306 | 59.0 | 1.51 | 6.7 |
| B | 84.25 | 102.43 | 156 | 59.1 | 0.57 | 5.4 |

B was closer; A was stronger. The same function, unchanged, was used for both records.

## 1. The record
![record](figures/fig1_record.png) ![first 60 s](figures/fig1b_first60s.png)

The first, weaker shaking is clearest on **Z** (P-wave); the later, much stronger shaking is largest on **N and E** (S and surface waves).
In the first 60 s the station is not really still: there is a small, continuous wobble (background noise, the microseism).

## 2. Spectrum
![fft](figures/fig2a_fft.png) ![loglog](figures/fig2b_loglog.png)

(a) `fftfreq` converts the array index into a physical frequency in Hz, so the axis has a meaning. The signal is real, so X[−f] is the complex conjugate of X[f]: the negative half carries no new information and the spectrum is mirrored.
(b) The quiet part is strongest at about 0.1–0.4 Hz (microseism, ocean waves). The earthquake adds most of its energy between about 0.05 and 10 Hz, far above the noise.

## 3. Filter
![filter](figures/fig3_filter.png)

(a) `np.allclose(ifft(fft(Z)).real, Z)` is `True`: the transform loses nothing, so we can edit the spectrum and come back to the time domain and only the edit changes the signal.
(b) a = 0.5 Hz removes the microseism peak (0.1–0.4 Hz); b = 10 Hz removes the high-frequency part where the earthquake is already below / at the noise floor.
(c) Z − clean is a slow oscillation (microseism) plus fast low-amplitude hiss, i.e. the noise, and the earthquake's very low-frequency tail.

## 4. Envelope
![envelopes](figures/fig4_envelopes.png)

Window too short (0.05 s): the envelope still follows individual oscillations and is jagged, so it crosses thresholds randomly. Too long (5 s): it is smoothed so much that the start of the wave is smeared in time and arrival times come out too early.

## 5. Arrival times
![arrivals](figures/fig5_arrivals.png)

tP = 108.42 s, tS = 144.08 s; the maximum of the horizontal envelope is at 152.03 s, about 8 s after tS.
Both waves leave the source together; only the *start* of each wave measures its travel time. The maximum of the S-wave comes later and depends on the source and on surface waves, so using it makes tS − tP too large and R too large.

## 6. Distance
R = (tS − tP)/(1/vS − 1/vP) = 306 km. An error of 1 s in tS changes R by about 8.6 km (298 to 315 km). Origin time = tP − R/vP = 59.0 s.

## 7. Spectrogram
![spectrogram](figures/fig7_spectrogram.png)

The P-wave arrives with the highest frequencies, the late surface waves with the lowest. The spectrogram shows *when* each frequency occurs; the single spectrum of step 2 mixes the whole record and cannot tell P from S from surface waves.

## 8. Magnitude
PGV = 1.51 cm/s, M = 6.7 (B: 0.57 cm/s, M = 5.4).
The same earthquake recorded twice as far away shows a smaller ground motion (amplitude decays with distance), so without the log10 R term its magnitude would be underestimated; the term corrects for distance. One magnitude unit more at the same distance: log10 PGV rises by 0.55, so PGV is 10^0.55 ≈ 3.5 times larger.

## 9. Whole system
`analyse.py` (function `analyse(csv_file)`), `report.py`, `results/events.csv`, `results/report.txt`.

## 10. Snakemake
(a) `snakemake --cores 1` after deleting `results/`: all three rules run.
(b) Second run: "Nothing to be done" — outputs exist and are newer than all inputs.
(c) Changing only wording in `report.py`: only `report` (and `all`) rerun; the slow `analyse` is skipped.
(d) Changing the cut-off in `analyse.py`: `analyse`, then `report` and `all` rerun, because the results depend on the code. A pipeline should redo exactly what is affected, no more and no less.
