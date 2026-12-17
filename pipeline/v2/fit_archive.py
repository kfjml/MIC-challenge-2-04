"""Passive complete fitter-input snapshots for public-image solver replay."""
import functools,inspect,math
import numpy as np
from pipeline.v2.replay import record_stage

def recorded_fitter(column,prefix,fitter):
    counter=0
    @functools.wraps(fitter)
    def call(*args,**kwargs):
        nonlocal counter
        index=counter;counter+=1
        bound=inspect.signature(fitter).bind(*args,**kwargs);bound.apply_defaults()
        values=dict(bound.arguments);spec=values.pop('spec');rows=values.pop('rows')
        noise=values.get('noise')
        if noise is not None:values['noise']={'class':type(noise).__name__,'values':dict(vars(noise))}
        record_stage(column,prefix+'_fit_input',rows,spec=spec,options=values,fit_index=index)
        result=fitter(*args,**kwargs);snapshot={};invalid=[]
        for key in ('z','x','cov_z','grad_z','H','raw_residuals','chi2_red'):
            if key not in result:continue
            value=np.asarray(result[key])
            if not np.isfinite(value).all():snapshot[key]=None;invalid.append(key)
            else:snapshot[key]=value.tolist()
        fit=result.get('fit')
        if fit is not None:
            snapshot['optimizer']={key:getattr(fit,key,None) for key in ('success','status','message','nfev')}
            for key in ('cost','optimality'):
                value=float(getattr(fit,key,float('nan')));snapshot['optimizer'][key]=value if math.isfinite(value) else None
        snapshot['numerical_diagnostics']=result.get('numerical_diagnostics')
        snapshot['polish']=result.get('polish')
        record_stage(column,prefix+'_fit_result',[],fit_index=index,result=snapshot,nonfinite_fields=invalid)
        return result
    return call
