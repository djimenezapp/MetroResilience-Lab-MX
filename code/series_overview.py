"""Weekly summary of the 195 station series for the viewer (visor/series195.json).

Each value is the mean of daily entries over the open days of a seven-day block
that starts on 1 January 2022. Blocks with fewer than four open days are null.
"""
import json
import pathlib
import sys

V = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else pathlib.Path(__file__).parents[1] / "visor")
base = json.loads((V / "base.json").read_text())
daily = {}
for p in (V / "lineas").glob("*.json"):
    daily.update(json.loads(p.read_text()))
out = []
for i in range(len(base["st"])):
    r, f = daily[str(i)]["r"], daily[str(i)]["f"]
    w = []
    for a in range(0, len(r) - 6, 7):
        o = [r[j] for j in range(a, a + 7) if f[j] != "4"]
        w.append(round(sum(o) / len(o)) if len(o) >= 4 else None)
    out.append({"w": w, "a": sum(c in "13" for c in f), "z": f.count("4")})
(V / "series195.json").write_text(json.dumps(out, separators=(",", ":")))
print(len(out), len(out[0]["w"]), sum(o["a"] for o in out), sum(o["z"] for o in out))
