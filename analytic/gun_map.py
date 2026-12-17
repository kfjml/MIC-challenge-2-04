"""Odd radial aberration of the public, rotationally symmetric gun, in source-angle units."""
import hashlib
from pathlib import Path
import numpy as np
if __package__:
    from . import design
else:  # Running python analytic/gun_map.py directly
    import design

DEPENDENCIES = {**design.DEPENDENCIES,
                "analytic/gun_map.py": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
CACHE = design.cache_path(DEPENDENCIES)


def build_map():
    build, load, RaySim = design._emtwin()
    from emtwin.RaySim import Rays
    scope = build(load(str(design.DESIGN_YAML)))
    rs = RaySim(scope, rtol=1e-10)
    rs.solve_design(verbose=False)
    m, _ = rs._paraxial_map(scope.source.z, design.Z_START)
    scale = 0.0005
    u = np.linspace(-1.5, 1.5, 61)
    q = np.zeros((len(u),4))
    q[:,2] = scale*u
    rays = Rays(scope.source.z,q,np.zeros(len(u)),np.ones(len(u)),np.zeros((len(u),2)))
    y,_ = rs.trace(rays,planes=[(design.Z_START,"end")],apertures=False).at("end")
    coeff = np.linalg.lstsq(np.c_[u,u**3,u**5],y-q@m.T,rcond=None)[0]
    return dict(angle_scale=scale, cubic=coeff[1].tolist(), quintic=coeff[2].tolist())


def load(refresh=False):
    return design.load_cached(CACHE, build_map, refresh)


def cache_status():
    return dict(status="verified", cache_sha256=design._digest(load()),
                dependency_sha256=DEPENDENCIES, action="verify_or_regenerate")


if __name__ == "__main__":
    print(CACHE, design._digest(load(refresh=True)))
