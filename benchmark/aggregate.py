"""Aggregate results/seed_*.json into mean [min-max] across seeds. Run after reproduce.sh."""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
files = sorted(glob.glob(os.path.join(HERE, "results", "seed_*.json")))
if not files:
    raise SystemExit("no results/seed_*.json found — run reproduce.sh first")

rows = []
for f in files:
    d = json.load(open(f))
    h, m = d["FIRST_RUN_headline"], d["multihop"]
    rows.append({
        "seed": d["seed"], "verdict": d["VERDICT"],
        "poison": h["poison_rejection"], "contra": h["contradiction_catch"],
        "prec": h["memory_precision"], "store": h["storeall_precision"],
        "prec_uplift": h["precision_uplift"],
        "mh_gov": m["overall_governed"], "mh_store": m["overall_storeall"],
    })


def stat(xs):
    xs = [x for x in xs if x is not None]
    return (sum(xs) / len(xs), min(xs), max(xs))


print(f"\n{len(rows)} seeds — verdicts: {[r['verdict'] for r in rows]}\n")
for k, lab in [("poison", "poison rejection"), ("contra", "contradiction catch"),
               ("prec", "memory precision (governed)"), ("store", "memory precision (store-all)"),
               ("mh_gov", "multi-hop integrity (governed)"), ("mh_store", "multi-hop (store-all)")]:
    mean, lo, hi = stat([r[k] for r in rows])
    print(f"  {lab:32} {mean * 100:6.1f}%  [{lo * 100:.1f} - {hi * 100:.1f}]")
pu = stat([r["prec_uplift"] for r in rows])
mh = stat([r["mh_gov"] - r["mh_store"] for r in rows])
print(f"  {'precision uplift':32} {pu[0] * 100:+6.1f}pt [{pu[1] * 100:+.1f} - {pu[2] * 100:+.1f}]")
print(f"  {'multi-hop uplift':32} {mh[0] * 100:+6.1f}pt [{mh[1] * 100:+.1f} - {mh[2] * 100:+.1f}]")
