import numpy as np
from scipy.optimize import minimize_scalar

PROJECTORS = ('diffraction_lens', 'intermediate_lens', 'projector_lens_1', 'projector_lens_2')


def transfer_matrix(spec, values, setting, object_z_m, *, step=1e-8, integration_density=64.):
    """Central ray-transfer derivative in constant-energy magnetic region."""
    from pipeline.v2 import exact_upstream as eu, nonlinear_spots as ns
    if not eu.Z_CONST <= object_z_m < eu.Z_CAM or not np.isfinite(step) or step <= 0:
        raise ValueError('Object must lie in the downstream magnetic region; positive step required')
    if not np.isfinite(integration_density) or integration_density <= 0:
        raise ValueError('Positive integration density required')
    if setting.get('dE', 0.) != 0:
        raise ValueError('This design reference supports nominal energy only')
    L, D, _, _ = eu.encode_LD_batch(spec, np.asarray(values)[None], [setting], default_lens=0.)
    rays = np.concatenate((np.eye(4), -np.eye(4)), axis=1) * step
    x, y, xp, yp = [np.ascontiguousarray(v) for v in rays]
    ns._trace_mag_bundle(L[0], D[0], x, y, xp, yp, float(object_z_m), eu.Z_CAM,
                         eu.CM_NOM, float(integration_density), .15, .001)
    final = np.stack((x, y, xp, yp))
    out = (final[:, :4] - final[:, 4:]) / (2 * step)
    if not np.all(np.isfinite(out)):
        raise ValueError('Nonfinite transfer matrix')
    return out


def ruler_metrics(matrix, diameter_m, angular_sd_rad, pixel_size_m):
    """Conservative local blur/size indicators, not a likelihood or precision bound."""
    m = np.asarray(matrix, float)
    if m.shape != (4, 4) or not np.all(np.isfinite(m)):
        raise ValueError('Finite 4x4 ray matrix required')
    if not all(np.isfinite(v) and v > 0 for v in (diameter_m, pixel_size_m)) or not np.isfinite(angular_sd_rad) or angular_sd_rad < 0:
        raise ValueError('Positive size/pixel scale and nonnegative angular spread required')
    mag = np.linalg.svd(m[:2, :2], compute_uv=False)
    if np.any(mag <= 0):
        raise ValueError('Singular position map cannot define a magnification ruler')
    blur = np.linalg.svd(m[:2, 2:], compute_uv=False)[0] * angular_sd_rad
    return dict(min_diameter_px=float(mag[-1] * diameter_m / pixel_size_m),
                max_diameter_px=float(mag[0] * diameter_m / pixel_size_m),
                angular_blur_px=float(blur / pixel_size_m),
                B_norm_m=float(np.linalg.norm(m[:2, 2:])),
                log_magnification=float(np.mean(np.log(mag))))


def focus_candidates(transfer, commands, *, tolerance_m=1e-5):
    """Find local B-block minima; never confuse A=0 poles with a focus root."""
    if not np.isfinite(tolerance_m) or tolerance_m <= 0:
        raise ValueError('Positive finite focus tolerance required')
    grid = np.asarray(commands, float)
    if grid.ndim != 1 or len(grid) < 3 or np.any(~np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
        raise ValueError('At least three strictly increasing finite commands required')
    def loss(c):
        b = transfer(float(c))[:2, 2:]
        return float(np.sum(b * b))
    costs = np.asarray([loss(c) for c in grid])
    results = []
    for i in range(1, len(grid) - 1):
        if costs[i] <= costs[i-1] and costs[i] <= costs[i+1]:
            fit = minimize_scalar(loss, bounds=(grid[i-1], grid[i+1]), method='bounded',
                                  options={'xatol': 1e-11})
            if fit.success and np.sqrt(fit.fun) <= tolerance_m:
                results.append(dict(command=float(fit.x), B_norm_m=float(np.sqrt(fit.fun))))
    return results


def profiled_direction_information(jacobian, direction, *, rcond=1e-10):
    j, d = np.asarray(jacobian, float), np.asarray(direction, float)
    if j.ndim != 2 or d.shape != (j.shape[1],) or not np.all(np.isfinite(j)) or not np.all(np.isfinite(d)) or np.linalg.norm(d) == 0:
        raise ValueError('Finite compatible Jacobian and nonzero direction required')
    d = d / np.linalg.norm(d)
    _, _, vh = np.linalg.svd(d[None], full_matrices=True)
    nuisance = j @ vh[1:].T
    signal = j @ d
    residual = signal - nuisance @ np.linalg.lstsq(nuisance, signal, rcond=rcond)[0]
    return float(residual @ residual)
