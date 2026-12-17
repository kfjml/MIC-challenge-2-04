"""Refit retained cells and rank extra settings without contacting an oracle."""
import argparse
import json
from pathlib import Path
import numpy as np
from posterior import restore
from experiment import select


def replay(checkpoint, output, count=0, objective="information"):
    pb,x,_ = restore(checkpoint)
    x,cov,chi = pb.fit(x,np.arange(len(x)),verbose=False)
    parameters = {f"{el}.{k}": [float(v),float(s)]
                  for (el,k,*_),v,s in zip(pb.spec,x,np.sqrt(cov.diagonal()))}
    extra = select(pb,x,count,objective,baseline_measured=True) if count else []
    report=dict(acquisitions_added=0,chi_squared_reduced=chi,parameters=parameters,extra_settings=extra)
    output.write_text(json.dumps(report,indent=2,allow_nan=False))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("checkpoint",type=Path)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--extra-settings",type=int,default=0)
    p.add_argument("--objective",choices=["information","deflector-z"],default="information")
    args=p.parse_args()
    replay(args.checkpoint,args.out,args.extra_settings,args.objective)
