"""PW5 - seismogram analysis: filter, envelopes, tP, tS, R, PGV, M."""
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

VP, VS = 6.2, 3.6          # km/s
A_CUT, B_CUT = 0.5, 10.0   # Hz band-pass cut-offs
WIN = 0.5                  # s, envelope window


def bandpass(x, fs, a, b):
    """Keep only the frequencies between a and b Hz (FFT -> zero -> iFFT)."""
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), 1 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0
    return np.fft.ifft(X).real


def envelope(x, fs, win_s):
    """Moving average of |x| over a window of win_s seconds."""
    w = max(1, int(round(win_s * fs)))
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")


def load(csv_file):
    d = pd.read_csv(csv_file)
    t = d["time_s"].to_numpy()
    fs = 1 / (t[1] - t[0])
    return t, fs, d["Z"].to_numpy(), d["N"].to_numpy(), d["E"].to_numpy()


def analyse(csv_file):
    t, fs, Z, N, E = load(csv_file)

    # step 3: filter
    Zf, Nf, Ef = (bandpass(c, fs, A_CUT, B_CUT) for c in (Z, N, E))

    # step 4: envelopes
    envZ = envelope(Zf, fs, WIN)
    envH = envelope(np.sqrt(Nf**2 + Ef**2), fs, WIN)

    # step 5: arrival times (start of shaking, not the maximum)
    tP = t[np.argmax(envZ > 0.05 * envZ.max())]
    after = t > tP + 2.0
    iS = np.argmax((envH > 0.10 * envH.max()) & after)
    tS = t[iS]
    peaks, _ = find_peaks(envH, height=0.5 * envH.max())
    t_max = t[peaks[np.argmax(envH[peaks])]]

    # step 6: distance and origin time
    R = (tS - tP) / (1 / VS - 1 / VP)
    t0 = tP - R / VP

    # step 8: magnitude from the RAW horizontal record
    PGV = np.sqrt(N**2 + E**2).max() * 100          # m/s -> cm/s
    M = (np.log10(PGV) + np.log10(R) + 1.0) / 0.55

    return dict(file=str(csv_file), tP_s=tP, tS_s=tS, t_Smax_s=t_max, R_km=R,
                origin_s=t0, PGV_cm_s=PGV, M=M)


if __name__ == "__main__":
    rows = [analyse(f"data/seismogram_{k}.csv") for k in ("A", "B")]
    import os
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).round(3).to_csv("results/events.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())
