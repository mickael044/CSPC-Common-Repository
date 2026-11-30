import pandas as pd

ev = pd.read_csv("results/events.csv")
lines = []
for _, r in ev.iterrows():
    lines.append(f"Earthquake {r['file']}: P arrives at {r['t_P_s']:.1f} s, S at {r['t_S_s']:.1f} s, "
                 f"so it was about {r['R_km']:.0f} km away "
                 f"(1 s error in tS changes this by {r['dR_per_1s_km']:.1f} km). "
                 f"It happened at t = {r['origin_time_s']:.1f} s. "
                 f"Peak ground velocity {r['PGV_cm_s']:.3f} cm/s, magnitude {r['M']:.2f}.")
closer = ev.loc[ev["R_km"].idxmin(), "file"]
stronger = ev.loc[ev["M"].idxmax(), "file"]
lines.append(f"Closer earthquake: {closer}. Stronger earthquake: {stronger}.")
with open("results/report.txt", "w") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))