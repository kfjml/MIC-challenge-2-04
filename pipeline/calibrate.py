"""Fit uncertainty scales on practice submissions and measure transfer to disjoint seeds."""
import argparse
import copy
import json
from pathlib import Path
from statistics import NormalDist

import numpy as np
import l1
from tem_twin3.column_oracle import ColumnOracle
from tem_twin3.column_oracle.score import score


def family(name, key):
    kind = "deflector" if name in l1.fs.DEFLECTORS else "lens" if name in l1.fs.LENSES else "aperture"
    return f"{kind}.{key}"


def apply(sub, scales, prior):
    result=copy.deepcopy(sub)
    for name, params in result["estimates"].items():
        for key,pair in params.items():
            pair[1] *= scales.get(family(name,key),scales["global"])
            ratio = pair[1]/prior[name,key]
            result["identifiability"][f"{name}.{key}"] = "well" if ratio<.1 else "coarse" if ratio<.5 else "not"
    return result


def read(paths):
    out=[]
    for path in paths:
        sub=json.loads(path.read_text())
        if not 0 <= sub["seed"] < 1000:
            raise ValueError("practice submissions required")
        oracle=ColumnOracle(sub["level"],sub["seed"])
        truth,nominal=oracle.truth(),oracle.nominal()
        rows=score(sub,truth,nominal)["rows"]
        out.append((sub,truth,nominal,rows))
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--train",type=Path,nargs="+",required=True)
    p.add_argument("--test",type=Path,nargs="+",required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--coverage-fit",action="store_true",help="expand each family to its empirical 95th absolute-error percentile")
    args=p.parse_args()
    train,test=read(args.train),read(args.test)
    sets=[{(s["level"],s["seed"]) for s,*_ in group} for group in (train,test)]
    if sets[0]&sets[1] or len({level for group in sets for level,_ in group})!=1:
        p.error("use separate seeds from one level")
    errors={}
    for sub,_,_,rows in train:
        for row in rows:
            name,key=row["parameter"].split(".")
            sigma=sub["estimates"][name][key][1]
            errors.setdefault(family(name,key),[]).append(abs(row["error"])/sigma)
    q=NormalDist().inv_cdf(.75)
    global_scale=max(np.median(np.concatenate(list(errors.values())))/q,1e-6)
    scales={"global":float(global_scale)}
    for group,values in errors.items():
        w=len(values)/(len(values)+8)
        scales[group]=float(np.exp(w*np.log(max(np.median(values)/q,1e-6))+(1-w)*np.log(global_scale)))
    if args.coverage_fit:
        scales={group:max(1.,float(np.quantile(values,.95))/2) for group,values in errors.items()}
        scales["global"]=max(1.,float(np.quantile(np.concatenate(list(errors.values())),.95))/2)
    results=[]
    for sub,truth,nominal,rows in test:
        prior={tuple(r["parameter"].split(".")):r["prior_sigma"] for r in rows}
        calibrated=apply(sub,scales,prior)
        def covered(submission):
            return sum(abs(row["error"]) <= 2*submission["estimates"][n][k][1]
                       for row in rows for n,k in [row["parameter"].split(".")])
        results.append(dict(seed=sub["seed"],raw=score(sub,truth,nominal)["total"],
                    parameters=len(rows),covered_raw=covered(sub),covered_family=covered(calibrated),
                    global_only=score(apply(sub,{"global":global_scale},prior),truth,nominal)["total"],
                    family=score(apply(sub,scales,prior),truth,nominal)["total"]))
    args.out.write_text(json.dumps(dict(level=train[0][0]["level"],train_seeds=sorted(seed for _,seed in sets[0]),
                                        scales=scales,test=results),indent=2))
