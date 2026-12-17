from functools import lru_cache

import numba as nb
import numpy as np
from scipy.fft import dct

CUTOFF = 20.
MAX_PHASE = 4.
ORDERS = (1, 3, 5, 7)


@nb.njit(cache=True)
def _rhs(angle, strength, state, out):


    t = np.tan(angle)
    jac = 1. + t*t
    inv = 1. / jac
    b = inv - 1. / (1. + CUTOFF**2)
    br0 = t * inv**2
    bz2 = (0.5 - 1.5*t*t) * inv**3
    br2 = 1.5 * t * (1.-t*t) * inv**4
    p = state[1]
    u = state[0] + t*p
    r2 = np.zeros(4)
    cross = np.zeros(4)
    rho = np.zeros(4)
    rho[0] = 1.
    force = np.zeros(4, np.complex128)
    for n in range(4):
        for i in range(n):
            j = n-1-i
            r2[n] += (u[i].conjugate()*u[j]).real
            cross[n] += (p[i].conjugate()*u[j]).imag
            rho[n] += .5*(p[i].conjugate()*p[j]).real
        for i in range(1, n):
            rho[n] -= .5*rho[i]*rho[n-i]

        force[n] = 1j*(b*p[n] - br0*u[n])
        for i in range(1, n+1):
            force[n] += (1j*r2[i]*(bz2*p[n-i] - br2*u[n-i])
                         + br0*cross[i]*p[n-i])
            for j in range(1, n-i+1):
                force[n] += br2*r2[i]*cross[j]*p[n-i-j]
        out[1, n] = 0j
        for i in range(n+1):
            out[1, n] += jac*strength*rho[i]*force[n-i]
        out[0, n] = -t*out[1, n]


@nb.njit(cache=True)
def _integrate(phase, u, p, steps):
    edge = np.arctan(CUTOFF)
    strength = phase / (edge - CUTOFF/(1.+CUTOFF**2))
    h = 2.*edge/steps
    y = np.zeros((2, 4), np.complex128)
    y[0, 0], y[1, 0] = u, p
    k = np.empty((4, 2, 4), np.complex128)
    trial = np.empty_like(y)
    for i in range(steps):
        angle = -edge + i*h
        _rhs(angle, strength, y, k[0])
        for j in range(1, 4):
            step = h if j == 3 else .5*h
            for m in range(2):
                for n in range(4):
                    trial[m,n] = y[m,n] + step*k[j-1,m,n]
            _rhs(angle + step, strength, trial, k[j])
        for m in range(2):
            for n in range(4):
                y[m,n] += h/6*(k[0,m,n] + 2*k[1,m,n] + 2*k[2,m,n] + k[3,m,n])

    return y


@nb.njit(cache=True, parallel=True)
def _jets(phases, u, p, steps):
    out = np.empty((len(phases), len(u), 2, 4), np.complex128)
    for k in nb.prange(len(phases)):
        for i in range(len(u)):
            coarse = _integrate(phases[k], u[i], p[i], steps)
            fine = _integrate(phases[k], u[i], p[i], 2*steps)
            out[k,i] = (16*fine - coarse)/15
    return out


def _basis(u, p, n):
    return np.stack([u**(n+1-i)*p**i*np.conj(u**(n-j)*p**j)
                     for i in range(n+2) for j in range(n+1)], axis=-1)


@lru_cache(maxsize=1)
def coefficients():
    """Polarize the homogeneous jets on the complex projective line."""
    count = 40
    phases = .5*MAX_PHASE*(1 + np.cos(np.pi*(np.arange(count)+.5)/count))
    j = np.arange(32)
    t = (j+.5)/len(j)
    u = np.sqrt(1.-t)
    p = np.sqrt(t)*np.exp(1j*np.pi*(3.-np.sqrt(5.))*j)
    jets = _jets(phases, u, p, 512)
    blocks = []
    for n in range(4):
        matrix = _basis(u, p, n)
        blocks.append(np.linalg.pinv(matrix) @ jets[:,:,:,n])
    values = np.concatenate(blocks, axis=1)
    coefs = dct(values, axis=0, type=2)/count
    coefs[0] *= .5
    coefs = np.ascontiguousarray(coefs)
    coefs.setflags(write=False)
    return coefs


@nb.njit(cache=True)
def _evaluate(table, phase, u, p, order):
    """Clenshaw in phase, then the homogeneous polynomials on a ray bundle."""
    if not (0. <= phase <= MAX_PHASE):
        raise ValueError("Phase outside universal lens domain")
    x = 2*phase/MAX_PHASE - 1.
    out = np.zeros((2, len(u)), np.complex128)
    up = np.ones((5,len(u)), np.complex128)
    pp = np.ones_like(up)
    for k in range(1,5):
        for r in range(len(u)):
            up[k,r] = up[k-1,r]*u[r]
            pp[k,r] = pp[k-1,r]*p[r]
    idx = 0
    for n in range((order+1)//2):
        for i in range(n+2):
            for j in range(n+1):
                for axis in range(2):
                    b1 = b2 = 0j
                    for k in range(len(table)-1, 0, -1):
                        b1, b2 = table[k,idx,axis] + 2*x*b1 - b2, b1
                    coef = table[0,idx,axis] + x*b1 - b2
                    for r in range(len(u)):
                        value = up[n+1-i,r]*pp[i,r]
                        value *= (up[n-j,r]*pp[j,r]).conjugate()
                        out[axis,r] += coef*value
                idx += 1
    return out


def transfer(phase, u, p, order=7):
    """Map one isolated K=20 lens, on 1D arrays of complex lab coordinates."""
    u, p = np.asarray(u, complex), np.asarray(p, complex)
    if order not in ORDERS or u.ndim != 1 or u.shape != p.shape:
        raise ValueError("Expected equal 1D bundles and order 1, 3, 5 or 7")
    return _evaluate(coefficients(), float(phase), u, p, order)
