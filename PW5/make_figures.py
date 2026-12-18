"""PW5 - all figures for the README (seismogram A)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import spectrogram, find_peaks
from analyse import *

t, fs, Z, N, E = load("data/seismogram_A.csv")
r = analyse("data/seismogram_A.csv")
tP, tS = r["tP_s"], r["tS_s"]
NS = len(t)

# 1 record
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 6))
for a, c, n in zip(ax, (Z, N, E), "ZNE"):
    a.plot(t, c * 1e3, lw=.5); a.set_ylabel(f"{n} (mm/s)")
ax[-1].set_xlabel("time (s)"); plt.savefig("figures/fig1_record.png", dpi=120); plt.close()
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 6))
for a, c, n in zip(ax, (Z, N, E), "ZNE"):
    a.plot(t[t < 60], c[t < 60] * 1e3, lw=.5); a.set_ylabel(f"{n} (mm/s)")
ax[-1].set_xlabel("time (s)"); plt.savefig("figures/fig1b_first60s.png", dpi=120); plt.close()

# 2 spectrum
X = np.fft.fft(Z); f = np.fft.fftfreq(NS, 1 / fs); amp = np.abs(X) / NS * 2
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(amp); ax[0].set_xlabel("array index"); ax[1].plot(f, amp); ax[1].set_xlabel("frequency (Hz)")
plt.savefig("figures/fig2a_fft.png", dpi=120); plt.close()
q = t < 60; Xq = np.fft.fft(Z[q]); fq = np.fft.fftfreq(q.sum(), 1 / fs)
aq = np.abs(Xq) / q.sum() * 2
plt.figure(figsize=(7, 4))
plt.loglog(fq[fq > 0], aq[fq > 0], label="quiet (0-60 s)"); plt.loglog(f[f > 0], amp[f > 0], label="whole record", alpha=.7)
plt.xlabel("frequency (Hz)"); plt.ylabel("amplitude (m/s)"); plt.legend(); plt.grid(which="both", alpha=.3)
plt.savefig("figures/fig2b_loglog.png", dpi=120); plt.close()

# 3 filter
print("ifft check:", np.allclose(np.fft.ifft(np.fft.fft(Z)).real, Z))
Zf, Nf, Ef = (bandpass(c, fs, A_CUT, B_CUT) for c in (Z, N, E))
fig, ax = plt.subplots(2, 1, sharex=True, figsize=(10, 5))
ax[0].plot(t, Z * 1e3, lw=.5, label="raw"); ax[0].plot(t, Zf * 1e3, lw=.5, label="filtered"); ax[0].legend()
ax[1].plot(t, (Z - Zf) * 1e3, lw=.5); ax[1].set_ylabel("removed (mm/s)"); ax[1].set_xlabel("time (s)")
plt.savefig("figures/fig3_filter.png", dpi=120); plt.close()

# 4 envelopes
H = np.sqrt(Nf**2 + Ef**2)
plt.figure(figsize=(10, 4))
for w in (0.05, 0.5, 5): plt.plot(t, envelope(Zf, fs, w) * 1e3, lw=.8, label=f"{w} s")
plt.legend(); plt.xlabel("time (s)"); plt.ylabel("envelope Z (mm/s)")
plt.savefig("figures/fig4_envelopes.png", dpi=120); plt.close()

# 5 arrivals
envH = envelope(H, fs, WIN)
fig, ax = plt.subplots(3, 1, sharex=True, figsize=(10, 6))
for a, c, n in zip(ax, (Z, N, E), "ZNE"):
    a.plot(t, c * 1e3, lw=.5); a.axvline(tP, c="g", label="tP"); a.axvline(tS, c="r", label="tS")
    a.axvline(r["t_Smax_s"], c="k", ls="--", label="max"); a.set_ylabel(f"{n} (mm/s)")
ax[0].legend(); ax[-1].set_xlabel("time (s)")
plt.savefig("figures/fig5_arrivals.png", dpi=120); plt.close()

# 6 uncertainty
for dt in (-1, 1): print("R for tS", dt, "s:", (tS + dt - tP) / (1/VS - 1/VP))
print("dR per 1 s:", 1 / (1/VS - 1/VP))

# 7 spectrogram
fx, ts, S = spectrogram(Z, fs=fs, nperseg=256)
m = fx <= 10
plt.figure(figsize=(10, 4)); plt.pcolormesh(ts, fx[m], 10*np.log10(S[m]), shading="auto")
plt.colorbar(label="dB"); plt.xlabel("time (s)"); plt.ylabel("frequency (Hz)")
plt.savefig("figures/fig7_spectrogram.png", dpi=120); plt.close()

# 8 magnitude
print("A:", r["PGV_cm_s"], r["M"], " PGV ratio for +1 M at same R:", 10**0.55)
