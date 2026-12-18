import os
import numpy as np
import pandas as pd

VP, VS = 6.2, 3.6          # km/s
A_HZ, B_HZ = 0.5, 10.0     # band-pass cut-offs (Hz)
WINDOW_S = 0.5             # envelope window (s)
FILES = ["data/seismogram_A.csv", "data/seismogram_B.csv"]


def load(csv_file):
    d = pd.read_csv(csv_file)
    cols = ["time_s", "Z", "N", "E"]
    for c in cols:   # tolerate text cells / decimal commas -> numbers (bad cells become NaN)
        d[c] = pd.to_numeric(d[c].astype(str).str.strip().str.replace(",", ".", regex=False),
                             errors="coerce")
    bad = int(d[cols].isna().sum().sum())
    if bad:
        print(f"WARNING {csv_file}: {bad} non-numeric/missing cells, filled by interpolation")
        d[cols] = d[cols].interpolate(limit_direction="both")
    t = d["time_s"].to_numpy()
    fs = 1.0 / (t[1] - t[0])
    return t, fs, d["Z"].to_numpy(), d["N"].to_numpy(), d["E"].to_numpy()


def bandpass(x, fs, a, b):
    X = np.fft.fft(x)
    f = np.fft.fftfreq(len(x), d=1 / fs)
    X[(np.abs(f) < a) | (np.abs(f) > b)] = 0     # delete everything outside a..b Hz
    return np.fft.ifft(X).real


def envelope(x, fs, window_s):
    w = max(1, int(round(window_s * fs)))
    return np.convolve(np.abs(x), np.ones(w) / w, mode="same")


def pick_arrivals(t, envZ, envH):
    tP = t[np.argmax(envZ > 0.05 * envZ.max())]
    idx = np.flatnonzero((t > tP + 2.0) & (envH > 0.10 * envH.max()))
    if len(idx) == 0:
        raise ValueError("no S arrival found")
    return tP, t[idx[0]]


def analyse(csv_file):
    t, fs, Z, N, E = load(csv_file)
    Zf, Nf, Ef = (bandpass(c, fs, A_HZ, B_HZ) for c in (Z, N, E))
    envZ = envelope(Zf, fs, WINDOW_S)
    envH = envelope(np.sqrt(Nf**2 + Ef**2), fs, WINDOW_S)
    tP, tS = pick_arrivals(t, envZ, envH)
    k = 1 / VS - 1 / VP
    R = (tS - tP) / k                                   # km
    dR_per_s = 1 / k                                    # km change per 1 s error in tS
    origin = tP - R / VP                                # s (same clock as time_s)
    pgv = np.max(np.sqrt(N**2 + E**2)) * 100            # m/s -> cm/s, raw record
    M = (np.log10(pgv) + np.log10(R) + 1.0) / 0.55
    return {"file": os.path.basename(csv_file), "fs_Hz": fs, "t_P_s": tP, "t_S_s": tS,
            "R_km": R, "dR_per_1s_km": dR_per_s, "origin_time_s": origin,
            "PGV_cm_s": pgv, "M": M}


if __name__ == "__main__":
    rows = [analyse(f) for f in FILES]
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(rows).to_csv("results/events.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))