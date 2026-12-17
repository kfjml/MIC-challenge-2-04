"""Score independently produced practice submissions, including interval coverage."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import l1
from tem_twin3.column_oracle import ColumnOracle
from tem_twin3.column_oracle.score import score


def evaluate(seeds, directory, repeats, extra, level="L1", isolated=None, quick=False):
    directory.mkdir(parents=True, exist_ok=True)
    records, families = [], {}
    for seed in seeds:
        start = time.perf_counter()
        try:
            path = directory / f"submission_{level}_seed{seed}.json"
            if level == "L1" and not isolated:
                sub, *_ = l1.run(seed=seed, repeats=repeats, extra_settings=extra, out=path,quick=quick)
            else:
                from column_fit import run
                sub = run(level, seed, out=path,isolated=isolated,quick=quick)
            oracle = ColumnOracle(level, seed)
            result = score(sub, oracle.truth(), oracle.nominal())
            for row in result["rows"]:
                name,key = row["parameter"].split(".")
                sigma = sub["estimates"][name][key][1]
                families.setdefault(oracle.nominal()[name]["kind"]+"."+key,
                                    []).append((abs(row["error"])/sigma, row["interval"]))
            records.append(dict(seed=seed, score=result["total"], acquisitions=sub["acquisitions"]))
        except Exception as exc:
            records.append(dict(seed=seed, score=0., failure=repr(exc)))
        records[-1]["seconds"] = time.perf_counter()-start
        print(records[-1], flush=True)
    return dict(seeds=records, mean=float(np.mean([r["score"] for r in records])),
                worst=min(records, key=lambda r:r["score"]),
                failures=sum("failure" in r for r in records),
                families={name:dict(count=len(values), median_abs_z=float(np.median(np.array(values)[:,0])),
                                    coverage_2sigma=float(np.mean(np.array(values)[:,0]<=2)),
                                    interval=float(np.mean(np.array(values)[:,1]))) for name,values in families.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--level", choices=("L1","L2","L3"), default="L1")
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 23, 37])
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--extra-settings", type=int, default=0)
    parser.add_argument("--isolated",action=argparse.BooleanOptionalAction,default=None)
    parser.add_argument("--quick",action="store_true")
    args = parser.parse_args()
    if any(s < 0 or s >= 1000 for s in args.seeds):
        parser.error("evaluation requires practice seeds")
    result = evaluate(args.seeds, args.directory, args.repeats, args.extra_settings,args.level,args.isolated,args.quick)
    (args.directory/"evaluation.json").write_text(json.dumps(result, indent=2))
