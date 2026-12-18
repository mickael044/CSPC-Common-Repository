"""PW5 - write a short summary of each earthquake."""
import pandas as pd

ev = pd.read_csv("results/events.csv")
ev["name"] = ["A", "B"][: len(ev)]
lines = []
for _, r in ev.iterrows():
    lines.append(
        f"Earthquake {r['name']}: P at {r.tP_s:.2f} s, S at {r.tS_s:.2f} s, "
        f"distance {r.R_km:.0f} km, origin time {r.origin_s:.1f} s, "
        f"PGV {r.PGV_cm_s:.2f} cm/s, magnitude {r.M:.1f}."
    )
close = ev.loc[ev.R_km.idxmin(), "name"]
strong = ev.loc[ev.M.idxmax(), "name"]
lines.append(f"\nCloser: earthquake {close}. Stronger: earthquake {strong}.")
open("results/report.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
