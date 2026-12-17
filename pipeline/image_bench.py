"""Warm, paired benchmark of lattice phase searches using identical illuminated pixels."""
import time
import numpy as np
from numba import njit, prange
import l1


@njit(parallel=True)
def direct(q, weights, shifts):
    scores = np.zeros(len(shifts))
    for k in prange(len(shifts)):
        for i in range(len(q)):
            if (q[i,0]-shifts[k,0])%1 >= l1.BAR and (q[i,1]-shifts[k,1])%1 >= l1.BAR:
                scores[k] += weights[i]
    return scores


def reference(img, px, lit, A):
    rr,cc=np.nonzero(lit)
    q=l1.pix_to_cam(np.c_[cc,rr],px,len(img)) @ np.linalg.inv(A).T / l1.P
    weights=img[rr,cc].astype(float)
    def grid(g):
        return np.array(np.meshgrid(g,g)).reshape(2,-1).T
    U=grid((np.arange(16)+.5)/16)
    u=U[np.argmax(direct(q,weights,U))]
    U=u+grid((np.arange(9)-4)/64)
    return A @ (U[np.argmax(direct(q,weights,U))]*l1.P)


if __name__ == "__main__":
    rng=np.random.default_rng(42)
    im=rng.poisson(3,(192,192))
    lit=np.ones_like(im,bool)
    args=(im,3e-6,lit,np.array([[80.,-23.],[23.,80.]]))
    np.testing.assert_allclose(reference(*args),l1._placement(*args))
    for f in (reference,l1._placement):
        times=[]
        for _ in range(5):
            t=time.perf_counter()
            f(*args)
            times.append(time.perf_counter()-t)
        print(f.__name__, float(np.median(times)))
