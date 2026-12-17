import json
from pathlib import Path

import numba as nb
import image_budget
from measurement_diagnostics import record_recovery
import numpy as np
from scipy.optimize import least_squares

import l1
from l1 import fs
from tem_twin3.column_oracle.score import prior_sigma


def unique_inputs(lens, *arrays):
    """Group jobs by kernel inputs, ignoring geometry of unpowered lenses."""
    active_lenses = lens.copy()
    active_lenses[lens[:, :, 2] == 0] = 0
    columns = [a.reshape(len(lens), -1) for a in (active_lenses, *arrays)]
    keys = np.ascontiguousarray(np.column_stack(columns))
    rows = keys.view(np.dtype((np.void, keys.strides[0]))).ravel()
    _, first, inverse = np.unique(rows, return_index=True, return_inverse=True)
    return first, inverse


def maps_for(inputs):
    first, inverse = unique_inputs(*inputs)
    maps = np.empty((len(first), 42))
    fs._run_batch_nb(*(a[first] for a in inputs), maps)
    return maps[inverse]


def blank_for(lens, c2, cm, maps, z, radius, source):
    first, inverse = unique_inputs(lens, c2, cm, maps, z)
    moments = _blank_features(lens[first], c2[first], cm[first], maps[first],
                              z[first], radius, source)
    return moments[inverse]


def current_for(lens, c2, cm, z):
    first, inverse = unique_inputs(lens, c2, cm, z)
    return _log_aperture_current(lens[first], c2[first], cm[first], z[first])[inverse]


@nb.njit(cache=True, parallel=True)
def _blank_features(Ls, c2s, cms, maps, aperture_z, radius, source_sigma):
    result = np.empty((len(Ls), 3))
    for k in nb.prange(len(Ls)):
        L = Ls[k]
        zs = np.array([fs.Z0, aperture_z[k], fs.ZSPEC])
        G = np.empty((3, 2, 2))
        fs._propagate(L, c2s[k], zs, G)
        spec_ap = fs._lab_nb(L, cms[k], G, zs, fs.ZSPEC, aperture_z[k])
        source_spec = maps[k, 16:32].reshape(4, 4)
        source_ap = spec_ap @ source_spec
        source_cam = maps[k, 0:16].reshape(4, 4) @ source_spec
        aperture_cam = np.linalg.solve(source_ap[:2, 2:].T.copy(), source_cam[:2, 2:].T.copy()).T
        source_image = source_cam[:2, :2] - aperture_cam @ source_ap[:2, :2]

        variance = (radius**2 / 4 * (aperture_cam**2).sum()
                    + source_sigma**2 * (source_image**2).sum())
        result[k, :2] = maps[k, 32:34]
        result[k, 2] = np.log(np.sqrt(2 * variance))
    return result


_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(24)


@nb.njit(cache=True)
def pixel_moments(beam, px):
    """Centroid and moment radius after binning a circular spot on the detector."""
    out = beam.copy()
    for i in range(len(beam)):
        radius = np.exp(beam[i,2])/px
        if radius > 8:

            out[i,2] += 0.5*np.log1p(1/(3*radius**2))
            continue
        variance = 0.
        for axis in range(2):
            centre = beam[i,axis]/px
            previous = 0.
            mean = second = 0.
            for k in range(int(np.floor(centre-radius)),int(np.ceil(centre+radius))):
                u = max(-1.,min(1.,(k+1-centre)/radius))
                cdf = .5+(np.arcsin(u)+u*np.sqrt(max(0.,1-u*u)))/np.pi
                mass = cdf-previous
                delta = k+.5-centre
                mean += mass*delta
                second += mass*delta*delta
                previous = cdf
            variance += max(second-mean*mean,0.)
            out[i,axis] = (centre+mean)*px
        out[i,2] = np.log(px*np.sqrt(max(2*variance,1e-20)))
    return out


@nb.njit(cache=True, parallel=True)
def _log_aperture_current(lenses, c2s, cms, aperture_z):
    """Log accepted solid angle up to a constant shared by one column."""
    out = np.empty(len(lenses))
    for k in nb.prange(len(lenses)):
        zs = np.array([fs.Z0, aperture_z[k]])
        G = np.empty((2, 2, 2))
        fs._propagate(lenses[k], c2s[k], zs, G)
        _, source = fs._source_map_nb(lenses[k], cms[k], 0.)
        transfer = fs._lab_nb(lenses[k], cms[k], G, zs, fs.Z0, aperture_z[k]) @ source
        det = transfer[0,2]*transfer[1,3] - transfer[0,3]*transfer[1,2]
        out[k] = -np.log(max(abs(det), 1e-40))
    return out


_DISC_NODES, _DISC_WEIGHTS = np.polynomial.legendre.leggauss(12)


@nb.njit(cache=True)
def clipped_spot_moments(beam, half):
    """First and second moments of a uniform circular spot inside a square detector."""
    out = beam.copy()
    for i in range(len(beam)):
        x, y, log_r = beam[i]
        radius = np.exp(log_r)
        if max(abs(x), abs(y)) + radius <= half:
            continue
        left = max(-1., (-half-x)/radius)
        right = min(1., (half-x)/radius)
        if left >= right:
            continue
        bottom, top = (-half-y)/radius, (half-y)/radius


        breaks = [np.arcsin(left), np.arcsin(right)]
        for edge in (bottom, top):
            if abs(edge) < 1:
                cross = np.sqrt(1-edge*edge)
                for u in (-cross, cross):
                    if left < u < right:
                        breaks.append(np.arcsin(u))
        breaks.sort()
        mass = mx = my = second = 0.
        for j in range(len(breaks)-1):
            mid = (breaks[j+1]+breaks[j])/2
            span = (breaks[j+1]-breaks[j])/2
            for k in range(len(_DISC_NODES)):
                angle = mid+span*_DISC_NODES[k]
                u, chord = np.sin(angle), np.cos(angle)
                lo, hi = max(-chord,bottom), min(chord,top)
                if hi <= lo:
                    continue
                w = span*_DISC_WEIGHTS[k]*chord*(hi-lo)
                mass += w
                mx += w*u
                my += w*(lo+hi)/2
                second += w*(u*u+(hi*hi+hi*lo+lo*lo)/3)
        if mass > 1e-12:
            mx /= mass
            my /= mass
            out[i,0] += radius*mx
            out[i,1] += radius*my
            out[i,2] += .5*np.log(max(1e-15,2*(second/mass-mx*mx-my*my)))
    return out


@nb.njit(cache=True)
def captured_fraction(beam, half):
    """Integrate intersections of vertical disc chords with the square detector."""
    out = np.empty(beam.shape[:2])
    for n in range(beam.shape[0]):
        for i in range(beam.shape[1]):
            cx,cy,logr = beam[n,i]
            r = np.exp(logr)
            if abs(cx)+r <= half and abs(cy)+r <= half:
                out[n,i] = 1.
                continue
            xa,xb = max(cx-r,-half), min(cx+r,half)
            width = max(xb-xa,0.)/2
            area = 0.
            for j in range(len(_NODES)):
                x = (xa+xb)/2 + width*_NODES[j]
                dy = np.sqrt(max(0.,r*r-(x-cx)**2))
                area += _WEIGHTS[j]*max(0.,min(half,cy+dy)-max(-half,cy-dy))
            out[n,i] = min(1.,width*area/(np.pi*r*r))
    return out


def captured_fraction_per_row(beam, half_by_row):
    """Use each recorded camera geometry; retain the scalar integration kernel."""
    half_by_row = np.asarray(half_by_row, dtype=float)
    if half_by_row.shape != (beam.shape[1],) or not np.isfinite(half_by_row).all() or np.any(half_by_row <= 0):
        raise ValueError("one positive detector half-width per captured row required")
    return np.concatenate([captured_fraction(beam[:, i:i+1], float(half))
                           for i, half in enumerate(half_by_row)], axis=1) if len(half_by_row) else np.empty(beam.shape[:2])


def moment(image, px):
    weights = image.sum()
    if weights == 0:
        raise ValueError("empty camera image")
    rows, cols = image.sum(1)/weights, image.sum(0)/weights
    axis = (np.arange(len(rows)) + 0.5 - len(rows)/2) * px
    cx, cy = cols @ axis, rows @ (-axis)
    r2 = 2 * (cols @ (axis-cx)**2 + rows @ (-axis-cy)**2)
    if r2 <= 0 or max(cols[0], cols[-1], rows[0], rows[-1]) > 0.002:
        raise ValueError("degenerate or clipped spot")
    return np.array([cx, cy, np.log(np.sqrt(r2))])


def design(hidden, level):
    settings = [dict(lens={}, deflector={}, down=[])]
    for name in hidden:
        if name in fs.LENSES:
            for factor in (0.95, 1.05):
                settings.append(dict(lens={name:factor}, deflector={}, down=[]))
            if level == "L3":
                settings.append(dict(lens={}, deflector={}, down=[name]))
        elif name in fs.DEFLECTORS:
            for direction in ((1,0),(0,1)):
                settings.append(dict(lens={}, deflector={name:direction}, down=[]))
    return settings


def set_optics(col, level, commands, down):
    targets = {name: float(commands.get(name, 1.)) for name in fs.LENSES}
    for name, value in targets.items():
        if not np.isfinite(value) or not 0. <= value <= 2.:
            raise ValueError(f'Lens target outside [0, 2]: {name}')
        if level == 'L3' and name in down and value == 2.:
            raise ValueError(f'DOWN approach at upper lens limit is impossible: {name}')
    col.reset()
    for name in fs.LENSES:
        value = targets[name]
        if level == "L3":
            col.set_lens(name, float(np.clip(value + (0.02 if name in down else -0.02), 0., 2.)))
        col.set_lens(name, value)


def camera_image(col, exposure, binning, setting):
    try:
        return image_budget.acquire(col, exposure_s=exposure, binning=binning)
    except ValueError as exc:
        if "zero-size array" not in str(exc):
            raise
        print(f"Skipping setting {setting}: oracle returned no usable rays", flush=True)
        return None


def verify_grating(col, level, pilot):
    commands = pilot["lens"]
    set_optics(col, level, commands, [])
    col.set_specimen(True)
    snap = camera_image(col, 0.05, 2, commands)
    pilot["verified_cells"] = 0
    if snap is None:
        return False
    try:
        xs, centres, _ = l1.measure(np.asarray(snap["image"]), snap["pixel_size_m"])
    except (ValueError, np.linalg.LinAlgError, IndexError) as exc:
        pilot["grating_error"] = str(exc)
        return False
    pilot["verified_cells"] = len(xs)
    if len(xs) < 4:
        return False
    pilot["cells"] = xs, centres
    pilot["cell_px"] = snap["pixel_size_m"]
    return True


def choose_illumination(col, level, limit=None):


    best = None
    scan = [(0.5,1.), (1.,1.), (0.75,1.), (1.25,1.), (1.5,1.)]
    for objective in (0.90,1.10,0.8,1.20):
        scan.extend((c3,objective) for c3 in (0.6,1.,1.4))
    pilots = []
    checked = 0
    for c3,objective in scan[:limit]:
        commands = {"c3_lens":c3,"objective_lens":objective}
        set_optics(col, level, commands, [])
        col.set_specimen(False)
        s = camera_image(col, 1e-5, 8, commands)


        if s is not None and s["electrons"] < 10000:
            s = camera_image(col, 0.005, 8, commands)
        if s is None:
            pilots.append(dict(lens=commands, error="no usable rays"))
            continue
        im = np.asarray(s["image"])
        fraction = im.sum()/max(s["electrons"],1.)
        try:
            spot = moment(im,s["pixel_size_m"])
            radius = np.exp(spot[2])/s["pixel_size_m"]
        except ValueError:
            spot = None
            radius = len(im)

        quality = min(float(fraction),1.) / (1 + abs(np.log(max(radius,1)/40.)))
        pilots.append(dict(lens=commands,fraction=float(fraction),radius_px=float(radius),
                           blank=spot if fraction >= 0.9 else None, px=s["pixel_size_m"],
                           half=len(im)*s["pixel_size_m"]/2))
        if best is None or quality > best[0]:
            best = (quality,commands)
        if fraction > 0.96 and 8 <= radius <= 90:
            if limit is not None:
                break
            if checked < 3:
                checked += 1
                if verify_grating(col, level, pilots[-1]):
                    return commands, pilots
    if best is None:
        raise ValueError("illumination scan produced no usable exposures")


    if limit is None:
        candidates = sorted((p for p in pilots if "fraction" in p and "verified_cells" not in p),
                            key=lambda p: min(p["fraction"],1.) /
                            (1 + abs(np.log(max(p["radius_px"],1)/40.))), reverse=True)
        for pilot in candidates[:3-checked]:
            if verify_grating(col, level, pilot):
                return pilot["lens"], pilots
    return best[1],pilots


def blank_with_recovery(col, setting):
    """Retry a lost beam at lower current and record the actual excitation."""
    snap = camera_image(col, 0.05, 4, setting)
    commands = setting["deflector"]
    if snap is not None or len(commands) != 1:
        return setting, snap
    name, xy = next(iter(commands.items()))
    if not name.startswith("beam_deflector"):
        return setting, None
    for scale in (0.25, 0.0625):
        reduced = tuple(scale*v for v in xy)
        col.set_deflector(name, *reduced)
        trial = {**setting, "deflector": {name: reduced}}
        snap = camera_image(col, 0.05, 4, trial)
        if snap is not None:
            return trial, snap
    return setting, None


def collect(col, level, settings, quick=False):
    rows = []
    for st in settings:
        commands = {**l1.BASE_LENS, **st["lens"]}
        set_optics(col, level, commands, st["down"])
        for name, direction in st["deflector"].items():
            col.set_deflector(name, *direction)
        col.set_specimen(False)
        st, snap = blank_with_recovery(col, st) if not quick else (st, camera_image(col, 0.05, 4, st))
        if snap is None:
            continue
        img, px = np.asarray(snap["image"]), snap["pixel_size_m"]
        try:
            if img.sum() < 0.9*snap["electrons"]:
                raise ValueError("beam misses the sensor")
            obs = moment(img, px)
        except ValueError:
            obs = None
        row = dict(setting=st, blank=obs, px=px, cells=None,
                   capture=float(img.sum()/max(snap["electrons"],1.)), half=len(img)*px/2)
        if snap.get("beam_current_A", 0) > 0:
            row["beam_current_A"] = snap["beam_current_A"]
        if not st["deflector"] and obs is not None:
            col.set_specimen(True)
            snap = camera_image(col, 0.05, 2, st)
            if snap is None:
                rows.append(row)
                continue
            cell_px = snap["pixel_size_m"]
            try:
                xs, c, _ = l1.measure(np.asarray(snap["image"]), cell_px)
                if len(xs) >= 4:
                    row["cells"] = xs, c
            except (ValueError, np.linalg.LinAlgError, IndexError) as error:
                event = record_recovery('column_cells', error, setting=st, column=col,
                                        fallback='retain_blank_without_cells')
                row.setdefault('rejections', []).append(event)
        rows.append(row)
    return rows


def collect_current_series(col):
    rows = []
    probes = [("c1_lens",1.,[]), ("c1_lens",0.85,[]), ("c1_lens",1.15,[]),
              ("c2_lens",0.85,[]), ("c2_lens",1.15,[]),
              ("c1_lens",1.,["c1_lens"]), ("c2_lens",1.,["c2_lens"])]
    for name,value,down in probes:
        lens = {name:value,"c3_lens":1.}
        set_optics(col,"L3",lens,down)
        col.set_specimen(False)
        snap = camera_image(col,1e-5,16,lens)
        if snap is not None and snap.get("beam_current_A",0)>0:
            rows.append(dict(setting=dict(lens=lens,down=down,deflector={}),cells=None,
                             blank=None,beam_current_A=snap["beam_current_A"]))
    return rows


def collect_isolated(col, level, tilted=False, reverse=False, skip_reference=False):
    if reverse and (level != "L3" or not tilted):
        raise ValueError("reverse probes require tilted L3 optics")
    base = {n:0. for n in fs.LENSES if n not in ("c1_lens","c2_lens")}
    probes = [({}, {})]
    for name in base:
        probes.extend([({name:value},{}) for value in (0.3,0.65,1.0,1.35)])
    for name in fs.DEFLECTORS:
        if name != "gun_deflector":
            for lens in ({},{"diffraction_lens":0.5}):
                probes.append((lens, {name:(6.,0.)}))
    if tilted:


        probes = [({name:value},{"beam_deflector_upper":(amp,0.)})
                  for name in base if name!="c3_lens"
                  for value in ((0.8,) if reverse else (0.45,0.8))
                  for amp in [0.5 if name=="objective_lens" else 4.]]
    return _collect_isolated_spots(col,level,base,probes,reverse,skip_reference=skip_reference)


def collect_condenser_probes(col):
    base = {n:0. for n in fs.LENSES}
    base["diffraction_lens"] = 0.5
    probes = [({"c1_lens":v,"c2_lens":v},{}) for v in (1.,0.85,1.15)]
    return _collect_isolated_spots(col,"L3",base,probes,False,record_current=True)


def collect_condenser_hysteresis(col):
    base = {n:0. for n in fs.LENSES}
    base.update(c1_lens=1., c2_lens=1., c3_lens=.65, diffraction_lens=.5)
    rows = []
    for name in ("c1_lens","c3_lens"):
        for reverse in (False,True):
            rows.extend(_collect_isolated_spots(col,"L3",base,[({name:base[name]}, {})],
                                                reverse,record_current=True))
    return rows


def _collect_isolated_spots(col,level,base,probes,reverse,record_current=False,skip_reference=False):
    rows = []
    for lens,deflector in probes:
        commands = {**base,**lens}
        down = list(lens) if reverse else []
        setting = dict(lens=commands,deflector=deflector,down=down)
        set_optics(col,level,commands,down)
        col.set_specimen(False)
        for name,xy in deflector.items():
            col.set_deflector(name,*xy)
        if skip_reference and not lens and not deflector:
            continue
        snap = camera_image(col,2e-5,4,setting)
        if snap is None:
            continue
        image,px = snap["image"],snap["pixel_size_m"]
        fraction = float(image.sum()/max(snap["electrons"],1.))
        try:
            spot = moment(image,px) if fraction>0.95 else None
        except ValueError:
            spot = None
        rows.append(dict(setting=setting, blank=spot, px=px, cells=None,
                         capture=fraction, half=len(image)*px/2, isolated=True,
                         detected=float(image.sum())))
        if record_current and snap.get("beam_current_A",0)>0:
            rows[-1]["beam_current_A"] = float(snap["beam_current_A"])
    return rows


def collect_gun_probes(col):
    """Measure signed gun response in two isolated downstream optics settings."""
    base = {name: 0. for name in fs.LENSES if name not in ("c1_lens", "c2_lens")}
    probes = [(lens, {"gun_deflector": (kick, 0.)})
              for lens in ({}, {"diffraction_lens": 0.5})
              for kick in (-0.5, 0.5)]
    return _collect_isolated_spots(col, "L3", base, probes, False)


def collect_projection_cells(col):
    rows = []
    for delta in ({},{"projector_lens_1":1.03},{"intermediate_lens":0.97}):
        lens = {**l1.BASE_LENS,**delta}
        setting = dict(lens=lens,deflector={},down=[])
        set_optics(col,"L1",lens,[])
        col.set_specimen(True)
        snap = camera_image(col,0.05,2,setting)
        if snap is None:
            continue
        try:
            xs,centres,_ = l1.measure(snap["image"],snap["pixel_size_m"])
        except (ValueError,np.linalg.LinAlgError,IndexError) as error:
            record_recovery('projection_cells', error, setting=setting, column=col,
                            fallback='skip_unresolved_cells')
            continue
        rows.append(dict(setting=setting,cells=(xs,centres),blank=None,px=snap["pixel_size_m"]))
    return rows


SKIP_STANDARD_REFERENCE = ('L1', 'L2', 'L3')


def run(level, seed, server=False, out=None, quick=False, mcmc=0, pilot_fit=False, current_series=False,
        isolated=None,condenser_probes=True,condenser_hysteresis=False,angular_transfer=None,finite_spots=None,skip_reference=None, gold_current=None, gun_probes=False, interval_scales=None):
    if (gold_current or gun_probes) and (level != "L3" or isolated is False or quick or pilot_fit or current_series):
        raise ValueError("gold currents and gun probes require the isolated L3 plan")
    if isolated is None:
        isolated = level in ("L1","L2","L3") and not (quick or pilot_fit or current_series)
    standard = isolated and level in ("L2","L3") and not (quick or pilot_fit or current_series)
    if angular_transfer is None:
        angular_transfer = "curve" if standard and condenser_probes else False
    if gold_current is None:
        gold_current = level == "L3" and angular_transfer == "curve" and condenser_probes
    if gold_current and (not angular_transfer or angular_transfer == "off" or not condenser_probes):
        raise ValueError("gold currents require the L3 gold and condenser plan")
    if angular_transfer == "off":
        angular_transfer = False
    if finite_spots is None:
        finite_spots = bool(standard or (level == "L1" and isolated))
    if finite_spots and not isolated:
        raise ValueError("finite spot moments require isolated measurements")
    if angular_transfer:
        if level not in ("L2","L3") or not isolated:
            raise ValueError("the angular transfer plan requires isolated L2/L3 acquisitions")
        condenser_hysteresis = level == "L3"
        import bragg
        angular_plan = json.loads((l1.HERE/"angular_validation"/"design.json").read_text())[level]
    if skip_reference is None:
        standard_plan = (isolated and not (quick or current_series or pilot_fit)
                         and (level == "L1" or (angular_transfer == "curve" and condenser_probes)))
        skip_reference = standard_plan and level in SKIP_STANDARD_REFERENCE
    if condenser_hysteresis and (not isolated or level != "L3" or not condenser_probes):
        raise ValueError("the condenser hysteresis pair requires the isolated L3 current plan")
    if current_series and level != "L3":
        raise ValueError("the C1/C2 current series requires L3")
    if server:
        from tem_twin3.column_oracle.client import ColumnClient
        col = ColumnClient()
        state = col.state()
        if (state["level"], state["seed"]) != (level, seed):
            raise ValueError("server level/seed mismatch")
    else:
        from tem_twin3.column_oracle import ColumnOracle
        col = ColumnOracle(level, seed)
    initial_acquisitions = col.state()["acquisitions"]
    hidden, nominal = col.hidden_parameters(), col.nominal()
    spec = []
    for name, keys in hidden.items():
        for key in keys:
            v = nominal[name].get(key, 1. if key == "gain" else 0.)
            spec.append((name, key, v, prior_sigma(key, nominal[name]), 0.))
    settings = design(hidden, level)
    if quick:
        settings = [dict(lens={},deflector={},down=[]),
                    dict(lens={"c3_lens":1.05},deflector={},down=[]),
                    dict(lens={"objective_lens":0.95},deflector={},down=[]),
                    dict(lens={},deflector={"beam_deflector_upper":(1,0)},down=[])]
        if level == "L3":
            settings.append(dict(lens={},deflector={},down=["c3_lens"]))
    if isolated:
        pilots = []
        rows = collect_isolated(col,level,skip_reference=skip_reference)
        rows.extend(collect_isolated(col,level,tilted=True))
        if level == "L3":
            rows.extend(collect_isolated(col,level,tilted=True,reverse=True))
            if condenser_probes:
                rows.extend(collect_condenser_probes(col))
            if condenser_hysteresis:
                rows.extend(collect_condenser_hysteresis(col))
        if angular_transfer:
            rows.extend(bragg.collect(col,level,angular_plan["settings"],record_current=gold_current))
            if angular_transfer == "curve":
                curve = json.loads((l1.HERE/"angular_validation"/"projector_curve.json").read_text())
                rows.extend(bragg.collect(col,level,curve[level]["settings"],paired=False))
        if gun_probes:
            rows.extend(collect_gun_probes(col))
        if level == "L1":
            rows.extend(collect_projection_cells(col))
    else:
        working, pilots = choose_illumination(col, level, limit=3 if quick else None)
        for st in settings:
            st["lens"] = {**working, **{n: v*working.get(n,1.) for n,v in st["lens"].items()}}
        print("working illumination",working,"pilot images",len(pilots),flush=True)
        rows = collect(col, level, settings, quick=quick)
    if current_series:
        rows.extend(collect_current_series(col))
    target = Path(out or l1.RUNS/f"submission_{level}_seed{seed}.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    acq = col.state()["acquisitions"]
    snapshot = dict(level=level,seed=seed,acquisitions=acq,initial_acquisitions=initial_acquisitions,
                    spec=spec,pilots=pilots,rows=rows,quick=quick,
                    short_fit=quick or isolated,isolated=isolated,cell_fit=isolated and level=="L1",
                    current_fit=current_series or (level=="L3" and isolated and condenser_probes))
    if gold_current:
        snapshot["gold_current"] = True
    if skip_reference:
        snapshot["groups_removed"] = ["reference"]
    if finite_spots:
        snapshot["finite_spots"] = True
    if angular_transfer:
        snapshot["angular_model"] = "finite"
        snapshot["angular_refine"] = angular_transfer == "curve"
    if isolated:
        snapshot["pixel_moments"] = True
    if level in ("L2","L3") and isolated:
        snapshot["objective_clipping"] = True
    if level == "L2" and isolated:
        snapshot["uncertainty_scales"] = {"global":1., "lens.gain":2., "lens.half_width_mm":1.25}
    if (level == "L1" and isolated) or level == "L3" or (level == "L2" and finite_spots and angular_transfer == "curve"):
        snapshot["objective_multistart"] = True
    if finite_spots and angular_transfer == "curve":
        scales_path = l1.HERE / "angular_validation" / "uncertainty_scales.json"
        snapshot["uncertainty_scales"] = json.loads(scales_path.read_text())[level]
    if snapshot["cell_fit"] and any(row["cells"] is not None for row in rows):
        calibration = json.loads((l1.HERE/"calibration_isolated_L1.json").read_text())
        snapshot["uncertainty_scales"] = calibration["scales"]
    if interval_scales is None and level == "L1" and isolated and finite_spots:
        interval_scales = json.loads((l1.HERE/"plan_reduction"/"L1_interval_candidate.json").read_text())
    if interval_scales is not None:
        snapshot["uncertainty_scales"] = {**snapshot.get("uncertainty_scales", {"global": 1.}), **interval_scales}
    target.with_suffix(".design.json").write_text(json.dumps(snapshot,indent=1,
                                     default=lambda value: np.asarray(value).tolist(),allow_nan=False))
    return fit_observations(snapshot,target,mcmc,pilot_fit=pilot_fit,current_fit=current_series)


def objective_start(rows, spec, centre, prior, lower, upper):
    """Estimate integrated objective field from isolated spot directions modulo pi."""
    drives, angles = [], []
    for row in rows:
        st = row["setting"]
        if not row.get("isolated") or row["blank"] is None or st["down"]:
            continue
        kick = st["deflector"].get("beam_deflector_upper")
        if not kick or not kick[0] or kick[1] or len(st["deflector"]) != 1:
            continue
        if any(v for n,v in st["lens"].items() if n!="objective_lens"):
            continue
        x,y = row["blank"][:2]
        if np.hypot(x,y) < 3*row["px"]:
            continue
        drives.append(st["lens"].get("objective_lens",0.))
        angles.append(np.arctan2(y,x))
    if 0. not in drives or len(set(drives)) < 3:
        return None
    names = [(n,k) for n,k,*_ in spec]
    if ("objective_lens","gain") not in names:
        return None
    width = names.index(("objective_lens","half_width_mm"))
    gain = names.index(("objective_lens","gain"))
    st = fs.Setting({}, {n:float(n=="objective_lens") for n in fs.LENSES},{},0.)
    phase = fs._chi_nb(st.L,st.cm,fs.D["deflectors"]["beam_deflector_upper"]["z"],fs.ZCAM)
    drives,angles = np.array(drives),np.array(angles)
    offset = np.angle(np.exp(2j*angles[drives==0]).mean())/2


    idx = [gain,width]
    limits = [np.prod(1+b[idx]*prior[idx]/centre[idx]) for b in (lower,upper)]
    factors = np.linspace(*limits,1001)
    loss = np.mean(np.sin(angles-offset-phase*factors[:,None]*drives)**2,axis=1)
    factor = factors[np.argmin(loss)]
    start = np.zeros(len(spec))
    start[width] = np.clip((factor-1)*centre[width]/prior[width],lower[width],upper[width])
    start[gain] = np.clip((factor/(1+start[width]*prior[width]/centre[width])-1)*centre[gain]/prior[gain],
                          lower[gain],upper[gain])
    return start


def correct_bound_height(result, spec):
    """Use a prior-predictive interval when the L3 objective height saturates."""
    if result["level"] != "L3":
        return
    from scipy.special import ndtr, ndtri
    name, key = "objective_lens", "z_mm"
    _, _, design, prior, _ = next(row for row in spec if tuple(row[:2]) == (name,key))
    pair = result["estimates"][name][key]
    distance = abs(pair[0]-design)/prior
    if distance < 2.5 - 1e-4:
        return


    quantile = ndtri(ndtr(-2.5) + 0.95*(ndtr(2.5)-ndtr(-2.5)))
    pair[1] = max(pair[1], (distance + quantile)*prior/2)
    result["identifiability"][f"{name}.{key}"] = "not"


def fit_observations(snapshot, target, mcmc=0, cell_fit=False, pilot_fit=False, current_fit=False, upper_z_prior_mm=None, cell_model="point"):
    level,seed = snapshot["level"],snapshot["seed"]
    spec = snapshot["spec"]
    current_fit = current_fit or snapshot.get("current_fit",False)
    short_fit = snapshot.get("short_fit",snapshot.get("quick",False))
    cell_fit = cell_fit or snapshot.get("cell_fit",False)
    rows = list(snapshot["rows"])
    for pilot in snapshot.get("pilots", []) if pilot_fit else ():
        if "half" in pilot:
            rows.append(dict(setting=dict(lens=pilot["lens"], deflector={}, down=[]),
                             blank=pilot["blank"], cells=None, px=pilot["px"],
                             capture=pilot["fraction"], half=pilot["half"]))
            if pilot.get("cells") is not None:
                rows.append(dict(setting=rows[-1]["setting"], blank=None, cells=pilot["cells"],
                                 px=pilot["cell_px"]))
    settings = [r["setting"] for r in rows]
    centre = np.array([s[2] for s in spec])
    prior = np.array([s[3] for s in spec])
    lower = np.full(len(spec), -2.5)
    upper = np.full(len(spec), 2.5)
    for j, (_, key, *_) in enumerate(spec):
        if key == "hysteresis":

            physical_max = centre[j] + 2.5*prior[j]
            centre[j], prior[j] = 0.002656, 0.001500
            lower[j], upper[j] = -centre[j]/prior[j], (physical_max-centre[j])/prior[j]
    currents = [i for i,r in enumerate(rows) if current_fit and r.get("beam_current_A",0)>0]
    if snapshot.get("gold_current"):
        unique_currents = {}
        for i in currents:
            setting = settings[i]
            key = tuple((setting["lens"].get(name, 1.), name in setting["down"])
                        for name in ("c1_lens", "c2_lens"))
            unique_currents.setdefault(key, i)
        currents = list(unique_currents.values())
    log_current = np.log([rows[i]["beam_current_A"] for i in currents])
    if len(currents)<2 and not any(row.get("capture",0) > 0 or row["cells"] is not None or row["blank"] is not None or row.get("bragg") is not None for row in rows):
        raise ValueError("no usable images")
    print("usable spot/cell settings", sum(r["blank"] is not None for r in rows),
          sum(r["cells"] is not None for r in rows), flush=True)
    ap = fs.D["apertures"]["c2_aperture"]
    capture_idx = [i for i,row in enumerate(rows) if row.get("capture") is not None]
    observed_fraction = np.array([rows[i]["capture"] for i in capture_idx])
    beam_rows = [i for i,row in enumerate(rows)
                 if row.get("capture") is not None or row["blank"] is not None]
    beam_index = {i:j for j,i in enumerate(beam_rows)}
    grating = {}
    for i,row in enumerate(rows):
        if row["cells"] is not None:
            xs,c = map(np.asarray,row["cells"])
            grating[i] = l1.local_A(xs,c)[0]
    full_cells = False
    if cell_fit and level not in ("L1","L2"):
        raise ValueError("nonlinear cell refinement currently supports L1 and L2")
    cell_rows = list(grating)
    diffraction_rows = [i for i,row in enumerate(rows) if row.get("bragg") is not None]
    if diffraction_rows:
        import bragg
    optics_rows = sorted(set(beam_rows).union(cell_rows, diffraction_rows))
    optics_index = {i:j for j,i in enumerate(optics_rows)}
    cell_points = [np.asarray(rows[i]["cells"][0]) for i in cell_rows]
    cell_settings = [settings[i] for i in cell_rows]

    penalty = np.ones(len(spec))
    fixed_z = None
    if upper_z_prior_mm is not None:
        idx = next(i for i,s in enumerate(spec) if tuple(s[:2]) == ("image_deflector_upper","z_mm"))
        if upper_z_prior_mm == 0:
            fixed_z = idx
        elif upper_z_prior_mm > 0:
            penalty[idx] = prior[idx] / upper_z_prior_mm
        else:
            raise ValueError("upper z prior width must be nonnegative")

    finite_rows = []
    if snapshot.get("finite_spots"):
        import spot_aberration
        finite_rows = [i for i in beam_rows if rows[i]["blank"] is not None
                       and rows[i].get("isolated") and spot_aberration.supported(settings[i])]
    finite_enabled = False
    angular_enabled = True

    def residual(Z):
        X = centre + np.atleast_2d(Z) * prior
        if fixed_z is not None:
            X[:,fixed_z] = centre[fixed_z]
        N, S = len(X), len(settings)
        enc = l1.encode_batch(spec, X, settings)
        z = np.full((N, S), ap["z"])
        L = enc[0].reshape(N, S, fs.NL, 5)
        for j,(name,key,*_) in enumerate(spec):
            if key == "hysteresis":
                signs = np.array([-1 if name in st["down"] else 1 for st in settings])
                L[:,:,fs.LENSES.index(name),2] *= 1 + X[:,j,None] * signs
            elif name == "c2_aperture":
                z[:] = X[:,j,None]*1e-3
        if optics_rows:
            optics_jobs = slice(None) if len(optics_rows)==S else (
                np.arange(N)[:,None]*S + optics_rows).ravel()
            maps = maps_for(tuple(a[optics_jobs] for a in enc))
            A = maps[:,38:42].reshape(N,len(optics_rows),2,2)
        if beam_rows:
            jobs = slice(None) if len(beam_rows)==S else (np.arange(N)[:,None]*S + beam_rows).ravel()
            map_jobs = slice(None) if beam_rows==optics_rows else (
                np.arange(N)[:,None]*len(optics_rows) + [optics_index[i] for i in beam_rows]).ravel()
            beam = blank_for(enc[0][jobs], enc[1][jobs], enc[2][jobs], maps[map_jobs], z.ravel()[jobs],
                                   ap["diameter"]/2, fs.D["source_size_fwhm"]/2.3548).reshape(N,len(beam_rows),3)
        if finite_rows and finite_enabled:
            finite = spot_aberration.predict_unique(spec,X,[settings[i] for i in finite_rows])
            beam[:,[beam_index[i] for i in finite_rows]] = finite
        pieces = []
        if diffraction_rows and angular_enabled:
            if snapshot.get("angular_model") == "paraxial":
                transfer = bragg.angular_transfer(maps).reshape(N,len(optics_rows))
                transfer = transfer[:, [optics_index[i] for i in diffraction_rows]]
            else:
                jobs = (np.arange(N)[:,None]*S + diffraction_rows).ravel()
                transfer = bragg.finite_transfer(enc,jobs).reshape(N,len(diffraction_rows))
            for i,prediction in zip(diffraction_rows,transfer.T):
                pieces.append(bragg.residual(prediction,rows[i]["bragg"],rows[i]["px"]))
        if len(currents) >= 2:
            current_jobs = (np.arange(N)[:, None] * S + currents).ravel()
            predicted = current_for(*(a[current_jobs] for a in enc[:3]), z.ravel()[current_jobs])
            delta = predicted.reshape(N, len(currents)) - log_current
            pieces.append((delta - delta.mean(axis=1,keepdims=True))/0.01)
        if capture_idx:
            fraction = captured_fraction_per_row(
                beam[:,[beam_index[i] for i in capture_idx]],
                [rows[i]["half"] for i in capture_idx])
            pieces.append((np.log(fraction+1e-4)-np.log(observed_fraction+1e-4))/0.25)
        for i,row in enumerate(rows):
            if row["blank"] is not None:
                px = row["px"]
                if row.get("isolated"):
                    radius_px = np.exp(row["blank"][2])/px


                    centre_sigma = max(0.03, radius_px / np.sqrt(max(row["detected"],1.))) * px
                    radius_sigma = max(0.012, 0.45/max(radius_px,1.)**2)
                else:
                    centre_sigma, radius_sigma = 2*px, 0.08
                predicted = beam[:,beam_index[i]]
                if (snapshot.get("objective_clipping") and row.get("isolated")
                        and settings[i]["lens"].get("objective_lens",1.) and any(any(v) for v in settings[i]["deflector"].values())):
                    predicted = clipped_spot_moments(predicted,row["half"])
                if snapshot.get("pixel_moments") and row.get("isolated"):
                    predicted = pixel_moments(predicted,px)
                pieces.append((predicted-row["blank"])/[centre_sigma,centre_sigma,radius_sigma])
            if i in grating and not full_cells:
                obs = grating[i]
                if row.get("grating_sigma"):
                    mat=A[:,optics_index[i]]
                    mag=.5*np.log(abs(np.linalg.det(mat))/abs(np.linalg.det(obs)))
                    angle=np.angle((mat[:,0,0]+mat[:,1,1]+1j*(mat[:,1,0]-mat[:,0,1])) /
                                   (obs[0,0]+obs[1,1]+1j*(obs[1,0]-obs[0,1])))
                    pieces.append(np.column_stack([mag,angle])/row["grating_sigma"])
                else:
                    pieces.append(((A[:,optics_index[i]]-obs)/max(np.linalg.norm(obs)*0.015,1.)).reshape(N,4))
        if full_cells and cell_rows:
            if cell_model == "illumination":
                pred = l1.illuminated_cells(spec,X,cell_settings,cell_points)
            elif cell_model == "area":
                pred = l1.Problem(spec,cell_area=True).predict_cells(X,cell_settings,cell_points)
            else:
                pred,_ = l1.predict_batch(spec,X,cell_settings,cell_points)
            for k,i in enumerate(cell_rows):
                observed = np.asarray(rows[i]["cells"][1])


                error = (pred[k::len(cell_rows),:len(observed)]-observed) / (
                    rows[i]["px"] * np.sqrt(len(observed)))


                rms = np.sqrt(np.mean(error**2,axis=(1,2))*len(observed))
                ratio = np.maximum(rms / 3.0, 1e-12)
                weight = np.sqrt(np.log1p(ratio**2))/ratio
                pieces.append(error.reshape(N,-1)*weight[:,None])
        r = np.concatenate(pieces,axis=1)


        robust = r*np.sqrt(2/(1+np.hypot(1,r/2)))
        return np.concatenate([robust,np.atleast_2d(Z)*penalty],axis=1)


    energized = {name for st in settings for name, xy in st.get("deflector", {}).items()
                 if any(xy)}
    active = [j for j, (name, *_) in enumerate(spec) if name not in fs.DEFLECTORS or name in energized]
    identity = np.eye(len(spec))

    def jac(z):
        h = 2e-4
        r = residual(np.vstack((z, z+h*identity[active])))
        J = np.zeros((r.shape[1], len(z)))
        J[:,active] = ((r[1:]-r[0])/h).T
        J[-len(z):] = identity * penalty
        return J
    rng = np.random.default_rng(42)
    trials = np.clip(rng.normal(size=(64,len(spec))),-2.45,2.45)
    trials = np.clip(trials,lower,upper)
    starts = [np.zeros(len(spec))]
    if not short_fit:
        costs = (residual(trials)**2).sum(axis=1)
        starts.append(trials[np.argmin(costs)])
    if level == "L3":
        angle_start = objective_start(rows,spec,centre,prior,lower,upper)
        if angle_start is not None:
            starts.append(angle_start)
    fits = [least_squares(lambda z: residual(z)[0], start, jac=jac,
                          bounds=(lower,upper),max_nfev=12 if short_fit else 80) for start in starts]
    if pilot_fit and short_fit and capture_idx and not np.any(fits[0].jac[:-len(spec)]):


        data_costs = (residual(trials)[:,:-len(spec)]**2).sum(axis=1)
        candidate = np.argmin(data_costs)
        if data_costs[candidate] < (fits[0].fun[:-len(spec)]**2).sum():
            fits.append(least_squares(lambda z: residual(z)[0], trials[candidate], jac=jac,
                                      bounds=(lower,upper),max_nfev=12))
    fit = min(fits,key=lambda result: result.cost)
    if diffraction_rows and snapshot.get("angular_refine"):

        angular_enabled = False
        warm = min((least_squares(lambda z: residual(z)[0], start, jac=jac,
                                  bounds=(lower,upper),max_nfev=12) for start in starts),
                   key=lambda r:r.cost)
        angular_enabled = True
        best_start = min((fit.x,warm.x),key=lambda z:np.sum(residual(z)**2))
        refined = least_squares(lambda z:residual(z)[0], best_start, jac=jac,
                                bounds=(lower,upper),max_nfev=60)
        if refined.cost < fit.cost:
            fit = refined
    if finite_rows:
        finite_enabled = True
        fit = least_squares(lambda z:residual(z)[0], fit.x, jac=jac,
                            bounds=(lower,upper),max_nfev=35)
    if cell_fit and cell_rows:
        full_cells = True
        fit = least_squares(lambda z: residual(z)[0], fit.x, jac=jac,
                            bounds=(lower,upper),max_nfev=80)
    branch_costs = None
    if snapshot.get("objective_multistart"):
        alternate = objective_start(rows,spec,centre,prior,lower,upper)
        cols = [i for i,(name,key,*_) in enumerate(spec)
                if name==("projector_lens_1" if level=="L1" else "objective_lens") and key in ("gain","half_width_mm")]
        start = fit.x.copy()
        if alternate is not None:
            start[cols] = alternate[cols]
        else:


            candidates = np.tile(start,(63,1))
            candidates[:,cols] = np.array([(g,w) for g in np.linspace(-2.5,2.5,7)
                                           for w in np.linspace(-2.5,2.5,9)])
            start = candidates[np.argmin(np.sum(residual(candidates)**2,axis=1))]
        other = least_squares(lambda z:residual(z)[0],start,jac=jac,
                              bounds=(lower,upper),max_nfev=60)
        branch_costs = [float(fit.cost),float(other.cost)]
        fit = min((fit,other), key=lambda r:r.cost)


    from local_covariance import central_residual_jacobian, local_gaussian_covariance, bound_diagnostics
    final_jac = central_residual_jacobian(residual, fit.x, 2e-4, active)
    final_jac[-len(spec):] = identity * penalty
    data_jac = final_jac[:-len(spec)]
    singular = np.linalg.svd(data_jac, compute_uv=False)
    sensitivity = np.linalg.norm(data_jac, axis=0)
    information = dict(settings=len(rows), grating_settings=len(grating),
                       directions_stronger_than_prior=int(np.count_nonzero(singular > 1)),
                       singular_values=singular.tolist(),
                       zero_sensitivity=[f"{name}.{key}" for (name,key,*_),value in zip(spec,sensitivity)
                                         if value < 1e-8])
    if branch_costs is not None:
        information["objective_branch_costs"] = branch_costs
    covariance = local_gaussian_covariance(final_jac)
    information["uncertainty_approximation"] = bound_diagnostics(fit.x, covariance, lower, upper)
    if information["uncertainty_approximation"]["active_or_near_bounds"]:
        failure = dict(reason="legacy_joint_bounded_posterior_not_implemented",
                       point_estimate_z=fit.x.tolist(), information=information)
        Path(target).with_suffix(".uncertainty_failure.json").write_text(json.dumps(failure, indent=2))
        raise RuntimeError("Legacy posterior release refused: boundary-sensitive covariance; "
                           "see .uncertainty_failure.json (no symmetric intervals emitted)")
    if snapshot.get("design_covariance"):
        information["design_covariance"]=covariance.tolist()
    sd = np.sqrt(np.diag(covariance))
    corr = covariance / np.outer(sd,sd)
    np.fill_diagonal(corr,0.)
    names = [f"{n}.{k}" for n,k,*_ in spec]
    information["strongest_correlations"] = {
        name:dict(partner=names[j],rho=float(corr[i,j]))
        for i,(name,j) in enumerate(zip(names,np.argmax(abs(corr),axis=1)))}
    if "objective_lens.gain" in names and "objective_lens.half_width_mm" in names:
        idx = [names.index("objective_lens.gain"),names.index("objective_lens.half_width_mm")]
        gain,width = (centre+fit.x*prior)[idx]


        gradient = np.array([width,gain])*prior[idx]
        variance = gradient @ covariance[np.ix_(idx,idx)] @ gradient
        information["objective_gain_times_half_width"] = dict(
            value_mm=float(gain*width),sigma_mm=float(np.sqrt(max(0.,variance))),
            gain_width_correlation=float(corr[idx[0],idx[1]]))
    Path(target).with_suffix(".information.json").write_text(json.dumps(information,indent=2))
    std = prior * np.sqrt(np.diag(covariance))
    est, verdict = {}, {}
    for (name,key,*_),v,s,p in zip(spec,centre+fit.x*prior,std,prior):
        est.setdefault(name,{})[key]=[float(v),float(s)]
        verdict[f"{name}.{key}"]="well" if s/p<0.1 else "coarse" if s/p<0.5 else "not"
    result=dict(team="analytic",level=level,seed=seed,acquisitions=snapshot["acquisitions"],
                estimates=est,identifiability=verdict)
    if "uncertainty_scales" in snapshot:
        from calibrate import apply
        result = apply(result,snapshot["uncertainty_scales"],
                       {(entry[0],entry[1]):float(p) for entry,p in zip(spec,prior)})
    correct_bound_height(result,spec)
    if fixed_z is not None:
        result["estimates"]["image_deflector_upper"]["z_mm"] = [centre[fixed_z],prior[fixed_z]]
        result["identifiability"]["image_deflector_upper.z_mm"] = "not"
    Path(target).write_text(json.dumps(result,indent=1,allow_nan=False))
    if mcmc:
        from posterior import bounded_compare
        prior_only = [j for j in range(len(spec)) if j not in active]
        report = bounded_compare(residual, fit.x, covariance, lower, upper, spec, mcmc,
                                 prior_only=prior_only)
        Path(target).with_suffix(".mcmc.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("snapshot",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--cell-fit",action="store_true")
    parser.add_argument("--pilot-fit",action="store_true",help="include illumination pilots and retry flat capture fits")
    parser.add_argument("--current-fit",action="store_true",help="fit relative aperture currents across settings")
    parser.add_argument("--pixel-moments",action="store_true",help="test detector-binned circular spot moments on isolated exposures")
    parser.add_argument("--mcmc",type=int,default=0)
    args=parser.parse_args()
    snapshot = json.loads(args.snapshot.read_text())
    if args.pixel_moments:
        snapshot["pixel_moments"] = True
    fit_observations(snapshot,args.out,args.mcmc,args.cell_fit,args.pilot_fit,args.current_fit)
