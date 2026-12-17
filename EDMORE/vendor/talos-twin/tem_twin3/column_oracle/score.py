# Adapted from EDMORE for the challenge harness.
from __future__ import annotations

import argparse
import json
import sys

from .oracle import ColumnOracle, PRIOR


def prior_sigma(key, nominal):
    return {"z_mm": PRIOR["z_mm"], "half_width_mm": PRIOR["half_width_rel"] * nominal.get("half_width_mm", 1.0),
            "gain": PRIOR["gain"], "hysteresis": PRIOR["hysteresis"],
            "gain_mT_per_unit": PRIOR["deflector_gain_rel"] * nominal.get("gain_mT_per_unit", 0.1),
            "rotation_deg": PRIOR["rotation_deg"]}[key]


def score(sub: dict, truth: dict, nominal: dict) -> dict:
    rows, acc, itv = [], [], []
    est = sub.get("estimates", {})
    for el, params in truth.items():
        for key, true in params.items():
            sp = prior_sigma(key, nominal.get(el, {}))
            e = est.get(el, {}).get(key)
            if e is None:
                a = i = 0.0
                err = None
            else:
                v, s = (float(e[0]), abs(float(e[1]))) if isinstance(e, (list, tuple)) else (float(e), 0.0)
                err = v - true
                a = max(0.0, 1.0 - abs(err) / sp)
                IS = 4 * s + 40 * max(0.0, abs(err) - 2 * s)
                i = 1.0 / (1.0 + IS / (4 * sp))
            acc.append(a); itv.append(i)
            rows.append(dict(parameter="%s.%s" % (el, key), truth=true, error=err, prior_sigma=sp, accuracy=a,
                             interval=i, claimed=sub.get("identifiability", {}).get("%s.%s" % (el, key))))
    total = 0.6 * sum(acc) / len(acc) + 0.4 * sum(itv) / len(itv)
    return dict(total=total, accuracy=sum(acc) / len(acc), interval=sum(itv) / len(itv), rows=rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Score a column reverse-engineering submission")
    ap.add_argument("submission")
    ap.add_argument("--allow-truth", action="store_true")
    a = ap.parse_args(argv)
    sub = json.load(open(a.submission))
    o = ColumnOracle(sub["level"], int(sub["seed"]))
    res = score(sub, o.truth(allow=a.allow_truth), o.public_nominal)
    w = sys.stdout.write
    w("%-40s %12s %12s %9s %9s  %s\n" % ("parameter", "error", "prior sigma", "accuracy", "interval", "claimed"))
    for r in res["rows"]:
        w("%-40s %12s %12.4g %9.3f %9.3f  %s\n" % (r["parameter"], "missing" if r["error"] is None else
                                                  "%.4g" % r["error"], r["prior_sigma"], r["accuracy"],
                                                  r["interval"], r["claimed"] or ""))
    w("\nscore %.3f  (accuracy %.3f, interval %.3f)\n" % (res["total"], res["accuracy"], res["interval"]))


if __name__ == "__main__":
    main()
