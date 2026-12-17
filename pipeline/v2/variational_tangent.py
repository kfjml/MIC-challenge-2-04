"""Analytic variational derivatives of the public relativistic ray equations."""
import numpy as np
import numba as nb
from pipeline.v2 import exact_upstream as eu

@nb.njit(cache=True, fastmath=True, inline="always")
def next_full_step_smooth(z, z_end, L, steps, D, ef, ld, df, hmax):
    h = hmax
    active = False
    z_next = z_end
    if z < eu.Z_CONST - 1e-13:
        for k in range(steps.shape[0]):
            d = steps[k, 1]
            z_lo = steps[k, 0] - steps[k, 3] * d
            z_hi = steps[k, 0] + steps[k, 3] * d
            if z < z_lo - 1e-13:
                if z_lo < z_next:
                    z_next = z_lo
            elif z < z_hi - 1e-13:
                active = True
                if z_hi < z_next:
                    z_next = z_hi
                u = (z - steps[k, 0]) / d
                hi = ef * d * (1.0 + 0.05 * u * u)
                if hi < h:
                    h = hi
    for i in range(L.shape[0]):
        if L[i, 2] == 0.0:
            continue
        a = L[i, 1]
        z_lo = L[i, 0] - L[i, 4] * a
        z_hi = L[i, 0] + L[i, 4] * a
        if z < z_lo - 1e-13:
            if z_lo < z_next:
                z_next = z_lo
        elif z < z_hi - 1e-13:
            active = True
            if z_hi < z_next:
                z_next = z_hi
            zeta = (z - L[i, 0]) / a
            hi = a * (1.0 + zeta * zeta) / ld
            if hi < h:
                h = hi
    for i in range(D.shape[0]):
        if D[i, 4] == 0.0 and D[i, 5] == 0.0:
            continue
        d = D[i, 2]; K = D[i, 3]
        z_lo = D[i, 0] - K * d; z_hi = D[i, 1] + K * d
        if z < z_lo - 1e-13:
            if z_lo < z_next:
                z_next = z_lo
        elif z < z_hi - 1e-13:
            active = True
            if z_hi < z_next:
                z_next = z_hi
            hi = df * d
            if hi < h:
                h = hi
    if not active:
        return True, z_next - z
    if h < 1e-6:
        h = 1e-6
    if z + h > z_next:
        h = z_next - z
    return False, h


@nb.njit(cache=True, fastmath=True)
def ray_rhs_jacobian(s,U0,U1,U2,U3,U4,B0,B1,B2,B3,by_d,bx_d):
    x,y,vx,vy=s
    r2=x*x+y*y;dr=np.array([2*x,2*y,0.,0.])
    bz=B0-.25*r2*B2;dbz=-.25*B2*dr
    br=-.5*B1+.0625*r2*B3;dbr=.0625*B3*dr
    bx=x*br+bx_d;dbx=x*dbr;dbx[0]+=br
    by=y*br+by_d;dby=y*dbr;dby[1]+=br
    has_e=U1!=0. or U2!=0. or U3!=0. or U4!=0.
    if has_e:
        phi=U0-.25*r2*U2+.015625*r2*r2*U4
        dphi=(-.25*U2+.03125*r2*U4)*dr
        gr=-.5*U2+.0625*r2*U4;dgr=.0625*U4*dr
        px=x*gr;dpx=x*dgr;dpx[0]+=gr
        py=y*gr;dpy=y*dgr;dpy[1]+=gr
        pz=U1-.25*r2*U3;dpz=-.25*U3*dr
    else:
        phi=U0;dphi=np.zeros(4)
        px=0.;py=0.;pz=0.;dpx=np.zeros(4);dpy=np.zeros(4);dpz=np.zeros(4)
    if phi<=0.:phi=1e-6;dphi[:]=0.
    ph=phi*(1.+eu.EPS*phi);dph=(1.+2.*eu.EPS*phi)*dphi
    rho2=1.+vx*vx+vy*vy;drho=np.array([0.,0.,2*vx,2*vy])
    cm=eu.ETA*np.sqrt(rho2/ph);dcm=.5*cm*(drho/rho2-dph/ph)
    mx=(1.+vx*vx)*by-vy*bz-vx*vy*bx
    dmx=(1.+vx*vx)*dby-vy*dbz-vx*vy*dbx
    dmx[2]+=2.*vx*by-vy*bx;dmx[3]+=-bz-vx*bx
    my=-(1.+vy*vy)*bx+vx*bz+vx*vy*by
    dmy=-(1.+vy*vy)*dbx+vx*dbz+vx*vy*dby
    dmy[2]+=bz+vy*by;dmy[3]+=-2.*vy*bx+vx*by
    ax=cm*mx;ay=cm*my;dax=dcm*mx+cm*dmx;day=dcm*my+cm*dmy
    if has_e:
        gs=1.+2.*eu.EPS*phi;ce=rho2*gs/(2.*ph)
        dce=ce*(drho/rho2+2.*eu.EPS*dphi/gs-dph/ph)
        ex=px-vx*pz;dex=dpx-vx*dpz;dex[2]-=pz
        ey=py-vy*pz;dey=dpy-vy*dpz;dey[3]-=pz
        ax+=ce*ex;ay+=ce*ey;dax+=dce*ex+ce*dex;day+=dce*ey+ce*dey
    velocity=np.array([vx,vy,ax,ay]);jac=np.zeros((4,4))
    jac[0,2]=1.;jac[1,3]=1.;jac[2]=dax;jac[3]=day
    return velocity,jac

@nb.njit(cache=True, fastmath=True)
def variational_rhs(z,state,tangent,L,D,phi0,steps):
    U0,U1,U2,U3,U4=eu._axial_U_full(z,phi0,steps)
    B0,B1,B2,B3=eu._axial_B_full(z,L);by,bx=eu._dipole_B(z,D)
    velocity,jac=ray_rhs_jacobian(state,U0,U1,U2,U3,U4,B0,B1,B2,B3,by,bx)
    variation=np.zeros((4,4))
    for i in range(4):
        for j in range(4):
            for k in range(4):variation[i,j]+=jac[i,k]*tangent[k,j]
    return velocity,variation

@nb.njit(cache=True, fastmath=True)
def trace_source_tangent(L,D,z_end,phi0,steps,ra,rap,rb,rbp,ef,ld,df,hmax):
    """Chief and full source tangent on the ordinary shared boundary-clamped RK4 schedule."""
    state=np.zeros(4);tangent=np.zeros((4,4))
    tangent[0,0]=ra;tangent[1,1]=ra;tangent[0,2]=rb;tangent[1,3]=rb
    tangent[2,0]=rap;tangent[3,1]=rap;tangent[2,2]=rbp;tangent[3,3]=rbp
    z=eu.Z_CUT
    while z<z_end-1e-13:
        drift,h=next_full_step_smooth(z,z_end,L,steps,D,ef,ld,df,hmax)
        if drift:
            state[0]+=h*state[2];state[1]+=h*state[3]
            tangent[0]+=h*tangent[2];tangent[1]+=h*tangent[3]
        else:
            eps=min(1e-13,.01*h)
            s1,j1=variational_rhs(z+eps,state,tangent,L,D,phi0,steps)
            s2,j2=variational_rhs(z+.5*h,state+.5*h*s1,tangent+.5*h*j1,L,D,phi0,steps)
            s3,j3=variational_rhs(z+.5*h,state+.5*h*s2,tangent+.5*h*j2,L,D,phi0,steps)
            s4,j4=variational_rhs(z+h-eps,state+h*s3,tangent+h*j3,L,D,phi0,steps)
            state+=h*(s1+2*s2+2*s3+s4)/6.
            tangent+=h*(j1+2*j2+2*j3+j4)/6.
        z+=h
    return state,tangent
