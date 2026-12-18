"""Steps 1-8 on seismogram_A.csv: produces the figures for the README (not part of the Snakefile)."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, spectrogram
from analyse import load, bandpass, envelope, pick_arrivals, A_HZ, B_HZ, VP, VS

os.makedirs("results", exist_ok=True)
t, fs, Z, N, E = load("data/seismogram_A.csv")
n = len(Z)
print("fs =", fs, "Hz, samples =", n, ", duration =", t[-1] - t[0], "s")

# 1. the record (mm/s) + zoom on first 60 s
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(9, 6))
for a, c, name in zip(ax, (Z, N, E), "ZNE"):
    a.plot(t, c * 1000, lw=0.5); a.set_ylabel(f"{name} (mm/s)")
ax[-1].set_xlabel("time (s)")
plt.tight_layout(); plt.savefig("results/01_record.png", dpi=120); plt.close()
q = t < 60
print("std of first 60 s (mm/s): Z %.4f N %.4f E %.4f" % tuple(np.std(c[q]) * 1000 for c in (Z, N, E)))

# 2. spectrum
X = np.fft.fft(Z); f = np.fft.fftfreq(n, d=1 / fs); amp = np.abs(X) / n * 2
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(amp); ax[0].set_xlabel("array index"); ax[0].set_ylabel("amplitude")
ax[1].plot(f, amp); ax[1].set_xlabel("frequency (Hz)")
plt.tight_layout(); plt.savefig("results/02a_fft_index_vs_freq.png", dpi=120); plt.close()
pos = f > 0
Xq = np.fft.fft(Z[q]); fq = np.fft.fftfreq(q.sum(), d=1 / fs); aq = np.abs(Xq) / q.sum() * 2
fig, ax = plt.subplots(figsize=(6, 4))
ax.loglog(fq[fq > 0], aq[fq > 0], label="quiet part (first 60 s)")
ax.loglog(f[pos], amp[pos], label="whole record", alpha=0.7)
ax.set_xlabel("frequency (Hz)"); ax.set_ylabel("amplitude"); ax.legend()
plt.tight_layout(); plt.savefig("results/02b_spectrum_loglog.png", dpi=120); plt.close()
print("quiet-noise peak frequency: %.3f Hz | whole-record peak: %.3f Hz" %
      (fq[fq > 0][np.argmax(aq[fq > 0])], f[pos][np.argmax(amp[pos])]))

# 3. inverse transform + band-pass
print("ifft(fft(Z)) == Z:", np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z))
Zf, Nf, Ef = (bandpass(c, fs, A_HZ, B_HZ) for c in (Z, N, E))
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(9, 5))
ax[0].plot(t, Z * 1000, lw=0.5, label="raw"); ax[0].plot(t, Zf * 1000, lw=0.5, label="filtered"); ax[0].legend()
ax[1].plot(t, (Z - Zf) * 1000, lw=0.5); ax[1].set_ylabel("Z - clean (mm/s)"); ax[1].set_xlabel("time (s)")
plt.tight_layout(); plt.savefig("results/03_filter.png", dpi=120); plt.close()

# 4. envelopes
H = np.sqrt(Nf**2 + Ef**2)
envZ, envH = envelope(Zf, fs, 0.5), envelope(H, fs, 0.5)
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(9, 5))
for w in (0.05, 0.5, 5):
    ax[0].plot(t, envelope(Zf, fs, w) * 1000, label=f"window {w} s")
ax[0].legend(); ax[0].set_ylabel("Z envelope (mm/s)")
ax[1].plot(t, envZ * 1000, label="Z"); ax[1].plot(t, envelope(Nf, fs, 0.5) * 1000, label="N")
ax[1].plot(t, envelope(Ef, fs, 0.5) * 1000, label="E"); ax[1].plot(t, envH * 1000, "k", label="horizontal")
ax[1].legend(); ax[1].set_xlabel("time (s)")
plt.tight_layout(); plt.savefig("results/04_envelopes.png", dpi=120); plt.close()

# 5. arrival times
tP, tS = pick_arrivals(t, envZ, envH)
pk, _ = find_peaks(envH)
tmax = t[pk[np.argmax(envH[pk])]]
fig, ax = plt.subplots(figsize=(9, 4))
ax.plot(t, envZ * 1000, label="Z env"); ax.plot(t, envH * 1000, label="horizontal env")
ax.axvline(tP, color="g", ls="--", label=f"tP={tP:.1f}"); ax.axvline(tS, color="r", ls="--", label=f"tS={tS:.1f}")
ax.axvline(tmax, color="k", ls=":", label=f"max={tmax:.1f}"); ax.legend(); ax.set_xlabel("time (s)")
plt.tight_layout(); plt.savefig("results/05_arrivals.png", dpi=120); plt.close()
print(f"tP={tP:.2f} s, tS={tS:.2f} s, time of horizontal max={tmax:.2f} s (tmax-tS={tmax - tS:.2f} s)")

# 6. distance
k = 1 / VS - 1 / VP
R = (tS - tP) / k
print(f"R={R:.1f} km, change of R for 1 s error in tS: {1 / k:.2f} km, origin time={tP - R / VP:.2f} s")

# 7. spectrogram of raw Z up to 10 Hz
fsp, ts, S = spectrogram(Z, fs=fs, nperseg=256)
m = fsp <= 10
fig, ax = plt.subplots(figsize=(9, 4))
pc = ax.pcolormesh(ts, fsp[m], 10 * np.log10(S[m] + 1e-30), shading="auto")
plt.colorbar(pc, label="dB"); ax.set_xlabel("time (s)"); ax.set_ylabel("frequency (Hz)")
plt.tight_layout(); plt.savefig("results/07_spectrogram.png", dpi=120); plt.close()

# 8. magnitude
pgv = np.max(np.sqrt(N**2 + E**2)) * 100
M = (np.log10(pgv) + np.log10(R) + 1.0) / 0.55
print(f"PGV={pgv:.3f} cm/s, M={M:.2f}; PGV factor for M+1 at same R: {10 ** 0.55:.2f}x")
print("M if log10(R) were ignored (same PGV, R doubled): change of M from log term =", np.log10(2) / 0.55)