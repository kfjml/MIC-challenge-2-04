import math
import numpy as np
import numba as nb
from pipeline.v2 import level1 as m
from pipeline.v2.level1 import (_illum_poly3_one, _invert_poly3_pt,
    _eval_poly3_xy, _eval_poly3_tp, _trace_mag_smooth, eu, ns)


def aperture_nodes(order, half_width):
    if isinstance(order,bool) or int(order)!=order or not 1<=order<=32:
        raise ValueError('integer quadrature order from 1 to 32 required')
    if not np.isfinite(half_width) or half_width<=0:
        raise ValueError('positive finite aperture half-width required')
    x,w=np.polynomial.legendre.leggauss(int(order))
    nodes=np.array([(a*half_width,b*half_width) for a in x for b in x])
    weights=np.array([a*b/4 for a in w for b in w])
    return np.ascontiguousarray(nodes),np.ascontiguousarray(weights)

@nb.njit(cache=True, fastmath=True)
def _cells_quadrature_one(L, D, z_ap, pts, npt, rap, u21, pinv3, mono3, nodes, weights, bragg_frac,
                  phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax, out):
    cm0 = eu.CM_NOM
    cf_xy, cf_tp = _illum_poly3_one(
        L, D, z_ap, rap, u21, pinv3, phi0, steps, ra_cut, rap_cut, rb_cut, rbp_cut, ld, df, hmax
    )
    x0 = cf_xy[0, 0]; y0 = cf_xy[0, 1]
    _, _, a0, b0, c0, d0 = _eval_poly3_xy(0.0, 0.0, cf_xy, mono3)
    det0 = a0 * d0 - b0 * c0
    idet0 = 1.0 / det0 if abs(det0) > 1e-30 else 0.0

    nq = len(nodes)
    K4 = nq * npt
    use_bragg = bragg_frac > 0.0
    ntot = (nq + 5) * npt if use_bragg else K4
    rx = np.empty(ntot); ry = np.empty(ntot)
    rxp = np.empty(ntot); ryp = np.empty(ntot)
    ws = np.empty(K4)
    th = ns.bragg_angle(0.0)
    kdx = np.array([0.0, th, -th, 0.0, 0.0])
    kdy = np.array([0.0, 0.0, 0.0, th, -th])

    for k in range(npt):
        for q in range(nq):
            idx = nq * k + q
            xq = pts[k, 0] + nodes[q, 0]
            yq = pts[k, 1] + nodes[q, 1]
            u, v, adet = _invert_poly3_pt(xq, yq, x0, y0, a0, b0, c0, d0, det0, idet0, cf_xy, mono3)
            tx, ty = _eval_poly3_tp(u, v, cf_tp, mono3)
            rx[idx] = xq; ry[idx] = yq
            rxp[idx] = tx; ryp[idx] = ty
            ws[idx] = weights[q] / max(adet, 1e-30)
        if use_bragg:
            uc, vc, _ = _invert_poly3_pt(pts[k, 0], pts[k, 1], x0, y0, a0, b0, c0, d0, det0, idet0, cf_xy, mono3)
            txc, tyc = _eval_poly3_tp(uc, vc, cf_tp, mono3)
            base = K4 + 5 * k
            for o in range(5):
                rx[base + o] = pts[k, 0]; ry[base + o] = pts[k, 1]
                rxp[base + o] = txc + kdx[o]; ryp[base + o] = tyc + kdy[o]

    _trace_mag_smooth(L, D, rx, ry, rxp, ryp, eu.Z_SPEC, eu.Z_CAM, cm0, ld, df, hmax)

    for k in range(npt):
        wsum = 0.0; cx = 0.0; cy = 0.0
        for q in range(nq):
            idx = nq * k + q
            w = ws[idx]
            wsum += w
            cx += w * rx[idx]; cy += w * ry[idx]
        cx /= wsum; cy /= wsum
        if use_bragg:
            base = K4 + 5 * k
            bx_m = 0.25 * (rx[base + 1] + rx[base + 2] + rx[base + 3] + rx[base + 4])
            by_m = 0.25 * (ry[base + 1] + ry[base + 2] + ry[base + 3] + ry[base + 4])
            cx += bragg_frac * (bx_m - rx[base])
            cy += bragg_frac * (by_m - ry[base])
        out[k, 0] = cx; out[k, 1] = cy


def grating_cells_quadrature(spec,X,settings,pts_list,*,order=4,default_lens=1.,
                              bragg_frac=m.CRYSTAL_SCATTER_FRAC,ld=144.,df=.25,hmax=4e-3):
    X=np.atleast_2d(np.asarray(X,float))
    nodes,weights=aperture_nodes(order,m.l1.P*(1-m.l1.BAR)/2)
    results=[]
    for st,pts in zip(settings,pts_list):
        pts=np.ascontiguousarray(pts,dtype=float)
        L,D,ap,_=eu.encode_LD_batch(spec,X,[st],default_lens=default_lens)
        out=np.empty((len(X),len(pts),2))
        for i in range(len(X)):
            _cells_quadrature_one(L[i],D[i],ap[i],pts,len(pts),eu.RAP_NOM,m._U21,m._PINV3,m._MONO3,
                nodes,weights,float(bragg_frac),eu.PHI0,eu.STEPS,eu._RA_CUT,eu._RAP_CUT,eu._RB_CUT,eu._RBP_CUT,
                float(ld),float(df),float(hmax),out[i])
        results.append(out)
    return results
