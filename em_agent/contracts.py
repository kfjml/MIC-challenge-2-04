from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from em_agent import ensure_repo_paths

ensure_repo_paths()

import fastsim as fs  # noqa: E402
from tem_twin3.column_oracle.oracle import LEVELS  # noqa: E402
from pipeline.v2.instrument_profile import PROFILE

LENSES_ALL = PROFILE.lenses
DEFLECTORS_ALL = PROFILE.deflectors
PRIOR = PROFILE.priors
PX1 = PROFILE.pixel_m
PX2 = 2 * PX1
PX4 = 4 * PX1
PX64 = 64 * PX1
HALF_CAM = PROFILE.half_camera_m
NPIX_GLOBAL = 64
NPIX_BIN4 = PROFILE.pixels // 4
PATCH_SIZE = 16
N_PEAK_PATCHES = 8
N_RIM_PATCHES = 16
N_PATCHES = N_PEAK_PATCHES + N_RIM_PATCHES  # 24

I_NOMINAL_A = 1e-9
MAX_SIM_ELECTRONS = float(PROFILE.max_electrons)
EXP_BLANK_S = 1e-4
EXP_SPECIMEN_S = 2e-4

HYST_LO, HYST_HI = PROFILE.hysteresis_bounds
HYST_MID = 0.5 * (HYST_LO + HYST_HI)  # 0.00275

LENS_IDX: dict[str, int] = {n: i for i, n in enumerate(LENSES_ALL)}
DEFL_IDX: dict[str, int] = {n: i for i, n in enumerate(DEFLECTORS_ALL)}


TRAIN_SIGMA_SCALE = 1.25
TRAIN_CUT_Z = 2.85


TRAIN_HYST_LO = -0.0005
TRAIN_HYST_HI = 0.0055


def build_param_spec_52() -> list[tuple[str, str, float, float, float, float, int]]:
    D = fs.D
    spec: list[tuple[str, str, float, float, float, float, int]] = []
    for n in LENSES_ALL:
        ld = D["lenses"][n]
        nom_z_mm = float(ld["z"]) * 1e3
        nom_a_mm = float(ld["a"]) * 1e3
        spec.append((n, "gain", 1.0, float(PRIOR["gain"]), -2.5, 2.5, 0))
        spec.append((n, "half_width_mm", nom_a_mm, float(PRIOR["half_width_rel"] * nom_a_mm), -2.5, 2.5, 0))
        spec.append((
            n, "hysteresis", HYST_MID, float(PRIOR["hysteresis"]),
            (HYST_LO - HYST_MID) / float(PRIOR["hysteresis"]),
            (HYST_HI - HYST_MID) / float(PRIOR["hysteresis"]),
            1,
        ))
        spec.append((n, "z_mm", nom_z_mm, float(PRIOR["z_mm"]), -2.5, 2.5, 0))

    for n in DEFLECTORS_ALL:
        dd = D["deflectors"][n]
        nom_z_mm = float(dd["z"]) * 1e3
        spec.append((n, "gain_mT_per_unit", 0.1, float(PRIOR["deflector_gain_rel"] * 0.1), -2.5, 2.5, 0))
        spec.append((n, "rotation_deg", 0.0, float(PRIOR["rotation_deg"]), -2.5, 2.5, 0))
        spec.append((n, "z_mm", nom_z_mm, float(PRIOR["z_mm"]), -2.5, 2.5, 0))

    for n in PROFILE.apertures:
        ap_z_mm = float(D["apertures"][n]["z"]) * 1e3
        spec.append((n, "z_mm", ap_z_mm, float(PRIOR["z_mm"]), -2.5, 2.5, 0))
    return spec


SPEC_52 = build_param_spec_52()
PARAM_NAMES: tuple[str, ...] = tuple(f"{e}.{k}" for e, k, *_ in SPEC_52)
PARAM_IDX: dict[tuple[str, str], int] = {(e, k): i for i, (e, k, *_) in enumerate(SPEC_52)}
CENTRE_52 = np.array([s[2] for s in SPEC_52], dtype=np.float64)
PRIOR_SIGMA_52 = np.array([s[3] for s in SPEC_52], dtype=np.float64)
LO_Z_ORACLE = np.array([s[4] for s in SPEC_52], dtype=np.float64)
HI_Z_ORACLE = np.array([s[5] for s in SPEC_52], dtype=np.float64)
IS_HYST_52 = np.array([bool(s[6]) for s in SPEC_52], dtype=bool)
HYST_ZERO_Z = float((0.0 - HYST_MID) / float(PRIOR["hysteresis"]))  # -1.375
TRAIN_HYST_LO_Z = float((TRAIN_HYST_LO - HYST_MID) / float(PRIOR["hysteresis"]))  # -1.625
TRAIN_HYST_HI_Z = float((TRAIN_HYST_HI - HYST_MID) / float(PRIOR["hysteresis"]))  # +1.375


def level_known_mask(level: str) -> tuple[np.ndarray, np.ndarray]:
    if level not in LEVELS:
        raise ValueError(f"Unknown level {level!r}; expected one of {tuple(LEVELS)}")
    cfg = LEVELS[level]
    hid_lenses = set(cfg["lenses"])
    hid_defls = set(cfg["deflectors"])
    hid_aps = set(cfg["apertures"])
    hid_hyst = bool(cfg["hysteresis"])

    known_mask = np.ones(len(SPEC_52), dtype=bool)
    known_z = np.zeros(len(SPEC_52), dtype=np.float64)
    for j, (el, key, *_) in enumerate(SPEC_52):
        if key == "hysteresis":
            known_z[j] = HYST_ZERO_Z
            if hid_hyst and el in hid_lenses:
                known_mask[j] = False
                known_z[j] = 0.0
        elif el in hid_lenses or el in hid_defls or el in hid_aps:
            known_mask[j] = False
            known_z[j] = 0.0
    return known_mask, known_z


def z_to_x(z: np.ndarray) -> np.ndarray:
    return CENTRE_52 + np.asarray(z, dtype=np.float64) * PRIOR_SIGMA_52


def x_to_z(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float64) - CENTRE_52) / PRIOR_SIGMA_52


def truth_dict_to_z(truth: dict, level: str = "L3") -> np.ndarray:
    """Convert ColumnOracle.truth() dict for any level L1/L2/L3 into full 52D z vector."""
    known_mask, known_z = level_known_mask(level)
    z = known_z.copy()
    for j, (el, key, c0, sp, *_) in enumerate(SPEC_52):
        if el in truth and key in truth[el]:
            z[j] = (float(truth[el][key]) - c0) / sp
    return z


def z_to_l3_spec_tuples(known_mask: np.ndarray | None = None) -> list[tuple]:
    """Return level3-compatible 7-tuple spec: (el, key, centre, sp, lo_z, hi_z, pw)."""
    out = []
    for j, (el, key, c0, sp, lo_z, hi_z, is_h) in enumerate(SPEC_52):
        pw = 0.0 if is_h else 1.0
        out.append((el, key, c0, sp, lo_z, hi_z, pw))
    return out


def compute_pub_approach_dirs(
    lens_cmds: np.ndarray,
    init_lens: np.ndarray | None = None,
    init_dir: np.ndarray | None = None,
) -> np.ndarray:
    lens_cmds = np.asarray(lens_cmds, dtype=np.float64)
    T, NL = lens_cmds.shape
    if NL != len(LENSES_ALL):
        raise ValueError("Lens command dimension does not match the instrument profile")
    cur_l = np.ones(NL, dtype=np.float64) if init_lens is None else np.array(init_lens, dtype=np.float64)
    cur_d = np.ones(NL, dtype=np.int8) if init_dir is None else np.array(init_dir, dtype=np.int8)
    dirs = np.empty((T, NL), dtype=np.int8)
    for t in range(T):
        for i in range(NL):
            v = float(np.clip(lens_cmds[t, i], 0.0, 2.0))
            if v > cur_l[i]:
                cur_d[i] = 1
            elif v < cur_l[i]:
                cur_d[i] = -1
            cur_l[i] = v
            dirs[t, i] = cur_d[i]
    return dirs


def sample_z_prior(rng: np.random.Generator, n: int, widened: bool = True) -> np.ndarray:
    Z = np.empty((n, len(SPEC_52)), dtype=np.float64)
    gauss_cols = ~IS_HYST_52
    hyst_cols = IS_HYST_52
    n_g = int(np.sum(gauss_cols))
    n_h = int(np.sum(hyst_cols))

    sigma = TRAIN_SIGMA_SCALE if widened else 1.0
    cut = TRAIN_CUT_Z if widened else 2.5
    x = rng.normal(0.0, sigma, size=(n, n_g))
    bad = np.abs(x) > cut
    while np.any(bad):
        x[bad] = rng.normal(0.0, sigma, size=int(np.sum(bad)))
        bad = np.abs(x) > cut
    Z[:, gauss_cols] = x

    if widened:
        Z[:, hyst_cols] = rng.uniform(TRAIN_HYST_LO_Z, TRAIN_HYST_HI_Z, size=(n, n_h))
    else:
        Z[:, hyst_cols] = rng.uniform(-1.125, 1.125, size=(n, n_h))
    return Z


def oracle_importance_weights(
    Z_samples: np.ndarray,
    known_mask: np.ndarray,
) -> np.ndarray:
    Z = np.asarray(Z_samples, dtype=np.float64)
    free = ~np.asarray(known_mask, dtype=bool)
    free_gauss = free & (~IS_HYST_52)
    free_hyst = free & IS_HYST_52

    in_support = np.ones(len(Z), dtype=bool)
    if np.any(free_gauss):
        in_support &= np.all(np.abs(Z[:, free_gauss]) <= 2.5, axis=1)
    if np.any(free_hyst):
        in_support &= np.all((Z[:, free_hyst] >= -1.125) & (Z[:, free_hyst] <= 1.125), axis=1)


    alpha = 0.5 * (1.0 - 1.0 / (TRAIN_SIGMA_SCALE ** 2))
    if np.any(free_gauss):
        log_w = -alpha * np.sum(Z[:, free_gauss] ** 2, axis=1)
    else:
        log_w = np.zeros(len(Z), dtype=np.float64)

    if not np.any(in_support):

        w = np.exp(log_w - np.max(log_w))
        return w / np.sum(w)

    log_w = np.where(in_support, log_w, -np.inf)
    log_w -= np.max(log_w[in_support])
    w = np.where(in_support, np.exp(log_w), 0.0)
    s = float(np.sum(w))
    return w / s if s > 0.0 else np.full(len(Z), 1.0 / len(Z), dtype=np.float64)


@dataclass(frozen=True)
class Action:
    """Single microscope control & acquisition command.

    Note: `tag` is strictly for logging/debugging and MUST NEVER be passed to neural_eyes.
    """
    lens_cmd: dict[str, float]
    defl_cmd: dict[str, tuple[float, float]] = field(default_factory=dict)
    specimen: bool = False
    exposure_s: float = EXP_BLANK_S
    binning: int = 4
    ht_offset_V: float = 0.0
    approach_down: tuple[str, ...] = ()
    tag: str = ""

    def full_lens_vector(self) -> np.ndarray:
        """Command targets used by MicroscopeEnv, including DOWN approach headroom."""
        v = np.zeros(9, dtype=np.float64)
        for n, val in self.lens_cmd.items():
            v[LENS_IDX[n]] = float(np.clip(val, 0.0, 1.95 if n in self.approach_down else 2.0))
        return v

    def full_defl_matrix(self) -> np.ndarray:
        """(5, 2) float64 deflector command matrix in units (missing deflectors = (0, 0))."""
        m = np.zeros((5, 2), dtype=np.float64)
        for n, (dx, dy) in self.defl_cmd.items():
            m[DEFL_IDX[n], 0] = float(np.clip(dx, -10.0, 10.0))
            m[DEFL_IDX[n], 1] = float(np.clip(dy, -10.0, 10.0))
        return m

    def to_setting_dict(self, pub_approach_dir: np.ndarray | None = None) -> dict[str, Any]:
        """Convert to level3-compatible setting dict."""
        lv = self.full_lens_vector()
        lens_d = {n: float(lv[i]) for i, n in enumerate(LENSES_ALL)}
        defl_d = {}
        for n, (dx, dy) in zip(DEFLECTORS_ALL, self.full_defl_matrix()):
            if float(dx) != 0.0 or float(dy) != 0.0:
                defl_d[n] = (float(dx), float(dy))
        if pub_approach_dir is not None:
            down = sorted(n for i, n in enumerate(LENSES_ALL) if int(pub_approach_dir[i]) == -1)
        else:
            down = sorted(self.approach_down)
        return {
            "lens": lens_d,
            "deflector": defl_d,
            "down": down,
            "specimen": bool(self.specimen),
            "exposure_s": float(self.exposure_s),
            "binning": int(self.binning),
            "ht_offset_V": float(np.clip(self.ht_offset_V, -20.0, 20.0)),
            "kind": self.tag or ("bragg" if self.specimen else "blank"),
        }

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "lens_cmd": {k: float(v) for k, v in self.lens_cmd.items()},
            "defl_cmd": {k: [float(xy[0]), float(xy[1])] for k, xy in self.defl_cmd.items()},
            "specimen": bool(self.specimen),
            "exposure_s": float(self.exposure_s),
            "binning": int(self.binning),
            "ht_offset_V": float(self.ht_offset_V),
            "approach_down": list(self.approach_down),
            "tag": str(self.tag),
        }


@dataclass
class ObservationFrame:
    """Immutable public observation record for one acquisition."""
    frame_id: str
    action: Action
    pub_approach_dir: np.ndarray          # (9,) int8 in {-1, +1}, strictly causal from public cmds
    beam_current_A: float | None          # None if acquisition failed
    electrons: float
    pixel_size_m: float
    img_64: np.ndarray                    # (64, 64) float32 log1p(counts)
    patches_16: np.ndarray                # (24, 16, 16) float32 log1p(counts) at native bin=4
    patch_meta: np.ndarray                # (24, 4) float32: (x_center_norm, y_center_norm, log_sum, px_m)
    img_raw_path: str | None = None
    extracted: dict[str, Any] = field(default_factory=dict)

    def copy_shallow(self) -> "ObservationFrame":
        return ObservationFrame(
            frame_id=self.frame_id,
            action=self.action,
            pub_approach_dir=self.pub_approach_dir.copy(),
            beam_current_A=self.beam_current_A,
            electrons=self.electrons,
            pixel_size_m=self.pixel_size_m,
            img_64=self.img_64,
            patches_16=self.patches_16,
            patch_meta=self.patch_meta,
            img_raw_path=self.img_raw_path,
            extracted=copy.deepcopy(self.extracted),
        )


@dataclass
class ObservationLog:
    level: str
    known_mask: np.ndarray                # (52,) bool
    known_z: np.ndarray                   # (52,) float64
    frames: list[ObservationFrame] = field(default_factory=list)
    acquisitions: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def for_level(cls, level: str, metadata: dict[str, Any] | None = None) -> "ObservationLog":
        km, kz = level_known_mask(level)
        return cls(level=level, known_mask=km, known_z=kz, frames=[], acquisitions=0, metadata=metadata or {})

    def __len__(self) -> int:
        return len(self.frames)

    def slice_prefix(self, n_frames: int) -> "ObservationLog":
        n = min(int(n_frames), len(self.frames))
        return ObservationLog(
            level=self.level,
            known_mask=self.known_mask.copy(),
            known_z=self.known_z.copy(),
            frames=[f.copy_shallow() for f in self.frames[:n]],
            acquisitions=n,
            metadata=copy.deepcopy(self.metadata),
        )

    def select_indices(self, indices: list[int]) -> "ObservationLog":
        return ObservationLog(
            level=self.level,
            known_mask=self.known_mask.copy(),
            known_z=self.known_z.copy(),
            frames=[self.frames[i].copy_shallow() for i in indices],
            acquisitions=len(indices),
            metadata=copy.deepcopy(self.metadata),
        )

    def to_neural_arrays(self) -> dict[str, np.ndarray]:
        """Pack frames into pure NumPy arrays ready for neural_eyes (strictly stripping tags!)."""
        if any(frame.extracted.get("features_only") for frame in self.frames):
            raise ValueError("Pixel inference requires original image features")
        T = len(self.frames)
        lens_cmd = np.zeros((T, 9), dtype=np.float32)
        defl_cmd = np.zeros((T, 5, 2), dtype=np.float32)
        specimen = np.zeros((T,), dtype=np.float32)
        pub_dirs = np.ones((T, 9), dtype=np.float32)
        log_curr = np.zeros((T,), dtype=np.float32)
        has_curr = np.zeros((T,), dtype=np.float32)
        img_64 = np.zeros((T, NPIX_GLOBAL, NPIX_GLOBAL), dtype=np.float32)
        patches_16 = np.zeros((T, N_PATCHES, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
        patch_meta = np.zeros((T, N_PATCHES, 4), dtype=np.float32)

        for t, fr in enumerate(self.frames):
            lens_cmd[t] = fr.action.full_lens_vector().astype(np.float32)
            defl_cmd[t] = fr.action.full_defl_matrix().astype(np.float32)
            specimen[t] = 1.0 if fr.action.specimen else 0.0
            pub_dirs[t] = fr.pub_approach_dir.astype(np.float32)
            if fr.beam_current_A is not None and fr.beam_current_A > 0.0 and math.isfinite(fr.beam_current_A):
                log_curr[t] = float(math.log(fr.beam_current_A / I_NOMINAL_A))
                has_curr[t] = 1.0
            img_64[t] = fr.img_64
            patches_16[t] = fr.patches_16
            patch_meta[t] = fr.patch_meta


        undefl = np.all(defl_cmd.reshape(T, 10) == 0.0, axis=1) & (has_curr > 0.5)
        undefl_map: dict[tuple, list[float]] = {}
        for t in range(T):
            if undefl[t]:
                key = (round(float(lens_cmd[t, 0]), 2), round(float(lens_cmd[t, 1]), 2), int(pub_dirs[t, 0]), int(pub_dirs[t, 1]))
                undefl_map.setdefault(key, []).append(float(log_curr[t]))
        for t in range(T):
            if has_curr[t] > 0.5 and (abs(float(defl_cmd[t, 0, 0])) + abs(float(defl_cmd[t, 0, 1])) > 1e-6):
                key = (round(float(lens_cmd[t, 0]), 2), round(float(lens_cmd[t, 1]), 2), int(pub_dirs[t, 0]), int(pub_dirs[t, 1]))
                if key in undefl_map:
                    log_curr[t] = float(np.median(undefl_map[key]))

        if np.any(undefl):
            ref_lc = float(np.median(log_curr[undefl]))
        elif np.any(has_curr > 0.5):
            ref_lc = float(np.median(log_curr[has_curr > 0.5]))
        else:
            ref_lc = 0.0
        rel_log_curr = np.where(has_curr > 0.5, log_curr - ref_lc, 0.0).astype(np.float32)

        return {
            "lens_cmd": lens_cmd,
            "defl_cmd": defl_cmd,
            "specimen": specimen,
            "pub_approach_dir": pub_dirs,
            "log_curr": log_curr,
            "rel_log_curr": rel_log_curr,
            "has_curr": has_curr,
            "img_64": img_64,
            "patches_16": patches_16,
            "patch_meta": patch_meta,
            "known_mask": self.known_mask.astype(np.float32),
            "known_z": self.known_z.astype(np.float32),
        }


@dataclass
class BeliefState:
    """Unified 52D posterior belief shared by neural_eyes, physics_solver, verify_physics, and active_bed."""
    z_mean: np.ndarray                    # (52,) float64
    z_sd: np.ndarray                      # (52,) float64 (> 0 on free params)
    samples: np.ndarray | None = None     # (K, 52) float64 joint posterior draws
    cov_z: np.ndarray | None = None       # (52, 52) float64 covariance
    source: str = "unknown"
    adjustments: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def x_mean(self) -> np.ndarray:
        return z_to_x(self.z_mean)

    def x_sd(self) -> np.ndarray:
        return np.maximum(self.z_sd, 1e-12) * PRIOR_SIGMA_52

    def mean_free_sd(self, known_mask: np.ndarray) -> float:
        free = ~np.asarray(known_mask, dtype=bool)
        return float(np.mean(self.z_sd[free])) if np.any(free) else 0.0

    def to_submission(
        self,
        level: str,
        seed: int,
        acquisitions: int,
        team: str = "em_agent",
    ) -> dict[str, Any]:
        """Export strictly compliant competition submission dict for L1, L2, or L3."""
        known_mask, _ = level_known_mask(level)
        xm = self.x_mean()
        xs = self.x_sd()
        est: dict[str, dict[str, list[float]]] = {}
        ident: dict[str, str] = {}
        for j, (el, key, c0, sp, *_) in enumerate(SPEC_52):
            if known_mask[j]:
                continue
            vm = float(xm[j]) if math.isfinite(float(xm[j])) else float(c0)
            vs = float(xs[j]) if (math.isfinite(float(xs[j])) and float(xs[j]) > 0.0) else float(sp)
            vs = max(vs, 1e-12)
            est.setdefault(el, {})[key] = [vm, vs]
            rel = vs / float(sp)
            ident[f"{el}.{key}"] = "well" if rel < 0.1 else "coarse" if rel < 0.5 else "not"
        return {
            "team": str(team),
            "level": str(level),
            "seed": int(seed),
            "acquisitions": int(acquisitions),
            "estimates": est,
            "identifiability": ident,
        }

    def evaluate_against_truth(
        self,
        truth: dict,
        nom: dict,
        level: str,
        seed: int,
        acquisitions: int,
    ) -> dict[str, Any]:
        """Compute official competition score + honest calibration metrics (dev seeds only)."""
        from tem_twin3.column_oracle.score import score as official_score

        sub = self.to_submission(level=level, seed=seed, acquisitions=acquisitions)
        sc = official_score(sub, truth, nom)
        known_mask, _ = level_known_mask(level)
        z_true = truth_dict_to_z(truth, level=level)
        free = ~known_mask

        err = np.abs(self.z_mean[free] - z_true[free])
        sd = np.maximum(self.z_sd[free], 1e-9)
        z_abs = err / sd


        j_og = PARAM_IDX[("objective_lens", "gain")]
        j_ow = PARAM_IDX[("objective_lens", "half_width_mm")]
        j_c1g = PARAM_IDX[("c1_lens", "gain")]
        j_c2g = PARAM_IDX[("c2_lens", "gain")]

        obj_err = bool(
            (not known_mask[j_og])
            and (
                abs(self.z_mean[j_og] - z_true[j_og]) > 0.8
                or abs(self.z_mean[j_ow] - z_true[j_ow]) > 0.8
            )
        )
        pole_trap = bool(
            (not known_mask[j_c1g])
            and (
                abs(self.z_mean[j_c1g] - z_true[j_c1g]) > 1.0
                or abs(self.z_mean[j_c2g] - z_true[j_c2g]) > 1.0
            )
        )
        return {
            "total": float(sc["total"]),
            "accuracy": float(sc["accuracy"]),
            "interval": float(sc["interval"]),
            "mae_sigma": float(np.mean(err)),
            "max_err_sigma": float(np.max(err)),
            "mean_sd_sigma": float(np.mean(sd)),
            "cov1s": float(np.mean(z_abs <= 1.0)),
            "cov2s": float(np.mean(z_abs <= 2.0)),
            "obj_branch_err": obj_err,
            "pole_trap": pole_trap,
            "acquisitions": int(acquisitions),
        }


def physical_prior_belief(known_mask: np.ndarray, known_z: np.ndarray) -> BeliefState:
    km = np.asarray(known_mask, dtype=bool)
    kz = np.asarray(known_z, dtype=np.float64)
    if km.shape != (len(SPEC_52),) or kz.shape != (len(SPEC_52),) or not np.isfinite(kz[km]).all():
        raise ValueError("Expected 52 coordinates with finite known values")
    cut = 2.5
    mass = math.erf(cut / math.sqrt(2.0))
    phi = math.exp(-0.5 * cut**2) / math.sqrt(2.0 * math.pi)
    variance = np.full(52, 1.0 - 2.0 * cut * phi / mass)
    width = HI_Z_ORACLE[IS_HYST_52] - LO_Z_ORACLE[IS_HYST_52]
    variance[IS_HYST_52] = width**2 / 12.0
    variance[km] = 0.0
    return BeliefState(
        z_mean=np.where(km, kz, 0.0), z_sd=np.sqrt(variance), cov_z=np.diag(variance),
        source="physical_prior", metadata={"n_frames": 0},
    )


VerdictType = Literal[
    "trusted",
    "branch_trap",
    "misspecified_curr",
    "misspecified_blur",
    "misspecified_cmd",
    "misspecified_optics",
    "insufficient_data",
]


@dataclass
class Diagnostics:
    """Objective per-channel forward-model verification result from Tool 3 (verify_physics)."""
    chi2_total: float
    chi2_by_channel: dict[str, float]
    n_obs_by_channel: dict[str, int]
    valid_frame_frac: float
    worst_frame_ids: list[str]
    verdict: VerdictType
    details: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "chi2_total": float(self.chi2_total),
            "chi2_by_channel": {k: float(v) for k, v in self.chi2_by_channel.items()},
            "n_obs_by_channel": {k: int(v) for k, v in self.n_obs_by_channel.items()},
            "valid_frame_frac": float(self.valid_frame_frac),
            "worst_frame_ids": list(self.worst_frame_ids),
            "verdict": str(self.verdict),
            "details": self.details,
        }


def extract_patches_deterministic(
    img_bin4: np.ndarray,
    pixel_size_m: float = PX4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = np.asarray(img_bin4, dtype=np.float64)
    H, W = raw.shape
    assert H == W, f"Expected square image, got {raw.shape}"


    if H >= NPIX_GLOBAL and H % NPIX_GLOBAL == 0:
        f64 = H // NPIX_GLOBAL
        counts_64 = raw.reshape(NPIX_GLOBAL, f64, NPIX_GLOBAL, f64).sum(axis=(1, 3))
    else:
        raise ValueError(f"Unsupported camera image size {raw.shape}")
    img_64 = np.log1p(np.maximum(counts_64, 0.0)).astype(np.float32)


    if H == NPIX_BIN4:
        grid4 = raw
        px_eff = float(pixel_size_m)
    elif H > NPIX_BIN4 and H % NPIX_BIN4 == 0:
        fb = H // NPIX_BIN4
        grid4 = raw.reshape(NPIX_BIN4, fb, NPIX_BIN4, fb).sum(axis=(1, 3))
        px_eff = float(pixel_size_m) * fb
    else:

        up = NPIX_BIN4 // H
        grid4 = np.repeat(np.repeat(raw, up, axis=0), up, axis=1) / float(up * up)
        px_eff = float(pixel_size_m) / float(up)


    tile_sums = grid4.reshape(NPIX_GLOBAL, PATCH_SIZE, NPIX_GLOBAL, PATCH_SIZE).sum(axis=(1, 3))
    log_tile = np.log1p(np.maximum(tile_sums, 0.0))


    def _binom_smooth(arr: np.ndarray, n_passes: int) -> np.ndarray:
        out = arr.copy()
        for _ in range(n_passes):
            p = np.pad(out, 1, mode="constant", constant_values=0.0)
            out = (
                p[0:-2, 0:-2] + 2.0 * p[0:-2, 1:-1] + p[0:-2, 2:]
                + 2.0 * p[1:-1, 0:-2] + 4.0 * p[1:-1, 1:-1] + 2.0 * p[1:-1, 2:]
                + p[2:, 0:-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:]
            ) * (1.0 / 16.0)
        return out

    s2 = _binom_smooth(log_tile, 2)
    s8 = _binom_smooth(s2, 6)  # total 8 passes -> smoothly domes even 10-tile wide flat discs
    smooth_masked = np.where(log_tile > 1e-6, s2 + 0.65 * s8, 0.0)


    padded = np.pad(smooth_masked, 1, mode="constant", constant_values=-1.0)
    nbr_max = np.maximum.reduce([
        padded[0:-2, 0:-2], padded[0:-2, 1:-1], padded[0:-2, 2:],
        padded[1:-1, 0:-2],                     padded[1:-1, 2:],
        padded[2:,   0:-2], padded[2:,   1:-1], padded[2:,   2:],
    ])
    is_peak = (smooth_masked >= nbr_max) & (log_tile > 1e-6)
    peak_rc = np.argwhere(is_peak)
    selected: list[tuple[int, int]] = []
    chosen_mask = np.zeros((NPIX_GLOBAL, NPIX_GLOBAL), dtype=bool)
    peak_suppress = np.zeros((NPIX_GLOBAL, NPIX_GLOBAL), dtype=bool)

    if len(peak_rc) > 0:
        vals = smooth_masked[peak_rc[:, 0], peak_rc[:, 1]]
        order = np.argsort(-vals, kind="mergesort")
        for idx in order:
            r, c = int(peak_rc[idx, 0]), int(peak_rc[idx, 1])
            if peak_suppress[r, c]:
                continue
            selected.append((r, c))
            chosen_mask[r, c] = True
            r_lo, r_hi = max(0, r - 2), min(NPIX_GLOBAL, r + 3)
            c_lo, c_hi = max(0, c - 2), min(NPIX_GLOBAL, c + 3)
            peak_suppress[r_lo:r_hi, c_lo:c_hi] = True
            if len(selected) >= N_PEAK_PATCHES:
                break


    if len(selected) < N_PEAK_PATCHES:
        rem = np.where(~chosen_mask, log_tile, -1.0).ravel()
        order = np.argsort(-rem, kind="mergesort")
        for flat_i in order:
            if rem[flat_i] <= 1e-6:
                break
            r, c = divmod(int(flat_i), NPIX_GLOBAL)
            selected.append((r, c))
            chosen_mask[r, c] = True
            if len(selected) >= N_PEAK_PATCHES:
                break


    gx = np.zeros_like(log_tile)
    gy = np.zeros_like(log_tile)
    gx[:, 1:-1] = 0.5 * (log_tile[:, 2:] - log_tile[:, :-2])
    gx[:, 0] = log_tile[:, 1] - log_tile[:, 0]
    gx[:, -1] = log_tile[:, -1] - log_tile[:, -2]
    gy[1:-1, :] = 0.5 * (log_tile[2:, :] - log_tile[:-2, :])
    gy[0, :] = log_tile[1, :] - log_tile[0, :]
    gy[-1, :] = log_tile[-1, :] - log_tile[-2, :]
    grad_mag = np.hypot(gx, gy)

    rim_score = np.where(~chosen_mask & (log_tile > 1e-6), grad_mag, -1.0).ravel()
    rim_order = np.argsort(-rim_score, kind="mergesort")
    for flat_i in rim_order:
        if len(selected) >= N_PATCHES:
            break
        if rim_score[flat_i] <= 0.0:
            break
        r, c = divmod(int(flat_i), NPIX_GLOBAL)
        selected.append((r, c))
        chosen_mask[r, c] = True


    if len(selected) < N_PATCHES:
        rem = np.where(~chosen_mask, log_tile, -1.0).ravel()
        order = np.argsort(-rem, kind="mergesort")
        for flat_i in order:
            if len(selected) >= N_PATCHES:
                break
            if rem[flat_i] <= 1e-6:
                break
            r, c = divmod(int(flat_i), NPIX_GLOBAL)
            selected.append((r, c))
            chosen_mask[r, c] = True


    patches_16 = np.zeros((N_PATCHES, PATCH_SIZE, PATCH_SIZE), dtype=np.float32)
    patch_meta = np.zeros((N_PATCHES, 4), dtype=np.float32)
    for m, (tr, tc) in enumerate(selected):
        r0 = tr * PATCH_SIZE
        c0 = tc * PATCH_SIZE
        if m < N_PEAK_PATCHES:
            tr_lo, tr_hi = max(0, tr - 1), min(NPIX_GLOBAL, tr + 2)
            tc_lo, tc_hi = max(0, tc - 1), min(NPIX_GLOBAL, tc + 2)
            sub_t = tile_sums[tr_lo:tr_hi, tc_lo:tc_hi]
            ssum = float(sub_t.sum())
            if ssum > 0.0:
                rr_t = (np.arange(tr_lo, tr_hi, dtype=np.float64) + 0.5)[:, None] * PATCH_SIZE
                cc_t = (np.arange(tc_lo, tc_hi, dtype=np.float64) + 0.5)[None, :] * PATCH_SIZE
                pr = int(math.floor(float(np.sum(sub_t * rr_t) / ssum) + 0.5))
                pc = int(math.floor(float(np.sum(sub_t * cc_t) / ssum) + 0.5))
            else:
                pr = r0 + PATCH_SIZE // 2
                pc = c0 + PATCH_SIZE // 2
            cr0 = int(np.clip(pr - PATCH_SIZE // 2, 0, NPIX_BIN4 - PATCH_SIZE))
            cc0 = int(np.clip(pc - PATCH_SIZE // 2, 0, NPIX_BIN4 - PATCH_SIZE))
        else:
            cr0, cc0 = r0, c0
        crop = grid4[cr0:cr0 + PATCH_SIZE, cc0:cc0 + PATCH_SIZE]
        patches_16[m] = np.log1p(np.maximum(crop, 0.0)).astype(np.float32)

        cx_px4 = cc0 + 0.5 * PATCH_SIZE  # [0, 1024]
        cy_px4 = cr0 + 0.5 * PATCH_SIZE  # [0, 1024] (row 0 = top = +HALF_CAM)
        x_norm = (cx_px4 / float(NPIX_BIN4)) * 2.0 - 1.0
        y_norm = 1.0 - (cy_px4 / float(NPIX_BIN4)) * 2.0
        patch_meta[m, 0] = float(x_norm)
        patch_meta[m, 1] = float(y_norm)
        patch_meta[m, 2] = float(math.log1p(max(float(np.sum(crop)), 0.0)))
        patch_meta[m, 3] = float(px_eff)

    return img_64, patches_16, patch_meta
