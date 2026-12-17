import numpy as np


def current_contrast_whitener(general_ids, pairs, *, sigma_log, rank_rtol=1e-12):
    general=list(general_ids);pairs=[tuple(p) for p in pairs]
    if any(len(p)!=2 for p in pairs):raise ValueError('pairs must have two acquisition IDs')
    sigma=float(sigma_log)
    if not np.isfinite(sigma) or sigma<=0 or not 0<rank_rtol<1:
        raise ValueError('positive fixed noise and valid rank tolerance required')
    ids=list(dict.fromkeys(general+[v for p in pairs for v in p]));index={v:i for i,v in enumerate(ids)}
    n=len(general);ng=n if n>=2 else 0
    A=np.zeros((ng+len(pairs),len(ids)))
    if ng:
        B=np.zeros((n,len(ids)))
        for row,key in enumerate(general):B[row,index[key]]=1
        A[:n]=B-B.mean(axis=0)
    for row,(up,down) in enumerate(pairs,ng):
        A[row,index[up]]+=1;A[row,index[down]]-=1
    U,s,_=np.linalg.svd(A,full_matrices=True)
    cutoff=(s[0]*rank_rtol if len(s) else 0.)
    rank=int(np.count_nonzero(s>cutoff))
    support=U[:,:rank];null=U[:,rank:]
    W=(support/(sigma*s[:rank])).T
    return dict(matrix=W,design=A,acquisition_ids=ids,rank=rank,n_rows=len(A),
                null_basis=null,pseudo_logdet=float(2*np.log(sigma*s[:rank]).sum()),
                rank_rtol=rank_rtol,sigma_log=sigma,
                assumption='independent per-acquisition log noise; common offset projected out')


def whiten_current_contrasts(residual_batch, model, *, null_atol=1e-10):
    """Whiten unscaled contrasts, refusing inconsistent deterministic redundancy."""
    r=np.asarray(residual_batch,float)
    if r.ndim<1 or r.shape[-1]!=model['n_rows'] or not np.isfinite(r).all():
        raise ValueError('invalid raw current contrast residual shape/value')
    null=r@model['null_basis']
    if np.any(np.abs(null)>null_atol):
        raise ValueError('residual violates shared-frame contrast identities')
    return r@model['matrix'].T


def build_added_current_noise(general_ids,pairs,*,sigma_noise,general_floor,pair_floor,rank_rtol=1e-12):
    values=np.asarray([sigma_noise,general_floor,pair_floor,rank_rtol],float)
    if not np.isfinite(values).all() or sigma_noise<0 or min(general_floor,pair_floor)<=0 or not 0<rank_rtol<1:
        raise ValueError('invalid fixed added noise/model floor/tolerance')
    base=current_contrast_whitener(general_ids,pairs,sigma_log=1.,rank_rtol=rank_rtol)
    n=len(general_ids);ng=n if n>=2 else 0;nr=base['n_rows']
    P=np.eye(ng)-np.ones((ng,ng))/ng if ng else np.zeros((0,0))
    C=np.eye(nr)*pair_floor**2
    C[:ng,:ng]=general_floor**2*P
    C+=sigma_noise**2*(base['design']@base['design'].T)


    if ng:
        U,_,_=np.linalg.svd(P);support=np.zeros((nr,nr-1))
        support[:ng,:ng-1]=U[:,:ng-1]
        support[ng:,ng-1:]=np.eye(nr-ng)
        null=np.zeros((nr,1));null[:ng,0]=1/np.sqrt(ng)
    else:support=np.eye(nr);null=np.zeros((nr,0))
    reduced=support.T@C@support
    vals,vec=np.linalg.eigh(reduced)
    if np.any(vals<=0):raise ValueError('nonpositive covariance on physical support')
    if sigma_noise==0:
        W=np.diag(np.r_[np.full(ng,1/general_floor),np.full(nr-ng,1/pair_floor)])
    else:
        Q=support@vec;W=(Q/np.sqrt(vals))@Q.T
    return dict(matrix=W,design=base['design'],acquisition_ids=base['acquisition_ids'],
                covariance=C,rank=len(vals),n_rows=nr,null_basis=null,
                pseudo_logdet=float(np.log(vals).sum()),sigma_noise=float(sigma_noise),
                general_floor=float(general_floor),pair_floor=float(pair_floor),
                assumption='legacy channel discrepancy plus added independent shared-acquisition readout noise; common offset cancels')
