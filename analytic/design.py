import copy
import hashlib
import json
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.v2.instrument_profile import PROFILE_PATH, PROFILE

VENDOR = ROOT / "EDMORE" / "vendor"
DESIGN_YAML = PROFILE.design_file
LENSES = list(PROFILE.lenses)
DEFLECTORS = list(PROFILE.deflectors)
Z_START = PROFILE.z_start_m


def _dependencies():
    files = [HERE / "design.py", ROOT / "pipeline/v2/instrument_profile.py", DESIGN_YAML]
    for folder in (VENDOR / "emtwin", VENDOR / "talos-twin/tem_twin3"):
        files.extend(folder.rglob("*.py"))
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(files)}
    hashes[str(PROFILE_PATH.relative_to(ROOT) if PROFILE_PATH.is_relative_to(ROOT) else PROFILE_PATH)] = PROFILE.sha256
    return hashes


def cache_path(dependencies):
    key = hashlib.sha256(json.dumps(dependencies, sort_keys=True).encode()).hexdigest()
    return ROOT / "runs/design_cache" / f"{key}.json"


DEPENDENCIES = _dependencies()
CACHE = cache_path(DEPENDENCIES)


def _emtwin():
    sys.path.insert(0, str(VENDOR / "talos-twin"))
    from tem_twin3 import edmore_emtwin
    edmore_emtwin.load()
    from emtwin.MicroscopeBuilder import build, load_tree
    from emtwin.RaySim import RaySim
    return build, load_tree, RaySim


def compute():
    build, load_tree, RaySim = _emtwin()
    scope = build(copy.deepcopy(load_tree(str(DESIGN_YAML))))
    rs = RaySim(scope, rtol=1e-8)
    rs.solve_design(verbose=False)                      # excitation 1.0 = the nominal focused column
    for n in ("objective_aperture", "sa_aperture"):
        scope.element(n).params["diameter"] = 0.02
    rs.refresh()
    d = dict(lenses={}, deflectors={}, apertures={})
    for n in LENSES:
        e = scope.element(n)
        d["lenses"][n] = dict(z=e.z, a=e.params["half_width"], B0=float(e.params["peak_field"]),
                              K=float(e.params.get("tail_cutoff", 20.0)))
    for n in DEFLECTORS:
        e = scope.element(n)
        d["deflectors"][n] = dict(z=e.z, length=float(e.params.get("length", 0.01)))
    for n in PROFILE.apertures:
        e = scope.element(n)
        d["apertures"][n] = dict(z=e.z, diameter=float(e.params["diameter"]))
    src = scope.source
    d["z_source"] = src.z
    d["z_start"] = Z_START
    d["z_spec"] = scope.sample.z
    d["z_cam"] = scope.detector(PROFILE.camera).z
    d["phi"] = float(rs.energy_at(0.6))                 # kinetic potential [V] below the accelerator
    if not np.isclose(d["phi"], 1000 * PROFILE.ht_kv):
        raise ValueError("Instrument voltage differs from the public column design")
    d["source_size_fwhm"] = float(src.virtual_source_size)
    d["energy_spread_fwhm"] = float(src.energy_spread)


    M, _ = rs._paraxial_map(src.z, Z_START)
    d["M_source_to_start_nominal"] = M.tolist()
    c1 = scope.element("c1_lens"); B1 = c1.params["peak_field"]; c1.params["peak_field"] = 0.0; rs.refresh()
    M, _ = rs._paraxial_map(src.z, Z_START)
    d["M_source_to_start"] = M.tolist()
    Md, _ = rs._paraxial_map(src.z, Z_START, dE=1.0)
    d["dM_source_to_start_dE"] = (Md - M).tolist()

    zt = np.linspace(d["lenses"]["c1_lens"]["z"] - 20.5 * d["lenses"]["c1_lens"]["a"], Z_START, 400)
    eps = 1.602176634e-19 / (2 * 9.1093837015e-31 * 299792458.0 ** 2)
    eta = np.sqrt(1.602176634e-19 / (2 * 9.1093837015e-31))
    ph = np.array([rs.energy_at(z) for z in zt]); ph = ph * (1 + eps * ph)
    d["tail_z"] = zt.tolist(); d["tail_cm"] = (eta / np.sqrt(ph)).tolist()

    d["tail_G"] = [np.array(rs._paraxial_map(src.z, z)[0])[np.ix_([0, 2], [0, 2])].tolist() for z in zt]

    from emtwin.RaySim import Rays
    gd = scope.element("gun_deflector"); resp = np.zeros((4, 2))
    for k, (fy, fx) in enumerate([(1e-4, 0.0), (0.0, -1e-4)]):
        gd.params["field_y"], gd.params["field_x"] = fy, fx; rs.refresh()
        r = rs.trace(Rays(src.z, np.zeros((1, 4)), np.zeros(1), np.ones(1), np.zeros((1, 2))),
                     planes=[(Z_START, "s")], apertures=False)
        resp[:, k] = r.at("s")[0][0] / 1e-4
    gd.params["field_y"], gd.params["field_x"] = 0.0, 0.0
    d["gun_deflector_response"] = resp.tolist()
    c1.params["peak_field"] = B1; rs.refresh()
    return d


def _digest(design):
    return hashlib.sha256(json.dumps(design, indent=1).encode()).hexdigest()


def load_cached(path, builder, refresh=False):
    """Reuse only a complete design matching the profile and simulator sources."""
    if not refresh:
        try:
            record = json.loads(path.read_text())
            if (record["schema_version"] == 1 and record["inputs"] == path.stem
                    and record["sha256"] == _digest(record["design"])):
                return record["design"]
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            pass
    design = builder()
    record = dict(schema_version=1, inputs=path.stem, sha256=_digest(design), design=design)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Parallel workers can start together. Never expose a partially written cache.
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        json.dump(record, tmp)
    Path(tmp.name).replace(path)
    return design


def load(refresh=False):
    return load_cached(CACHE, compute, refresh)


def cache_status():
    return dict(status="verified", cache_sha256=_digest(load()),
                dependency_sha256=DEPENDENCIES, action="verify_or_regenerate")


if __name__ == "__main__":
    print(CACHE, _digest(load(refresh=True)))
