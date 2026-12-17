"""Public instrument settings for the analytical Titan solver."""
from __future__ import annotations

import hashlib
import math
import os
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Mapping

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE = ROOT / "profiles/titan_3217.yaml"
_REQUIRED_KEYS = {
    "priors": {"z_mm", "half_width_rel", "gain", "hysteresis", "deflector_gain_rel", "rotation_deg"},
    "noise": {"curr_rel", "curr_pair_rel", "s1_c_floor_px", "s1_tilted_c_floor_px",
              "s1_gun_c_floor_px", "s1_r_floor", "s2b_c_floor_px", "hyst_blank_diff_px",
              "bragg_rel_floor", "bragg_px_floor", "grat_model_per", "grat_px_floor",
              "grat_corr_power", "grat_diff_px"},
}


@dataclass(frozen=True)
class InstrumentProfile:
    name: str
    design_file: Path
    ht_kv: float
    z_start_m: float
    lenses: tuple[str, ...]
    deflectors: tuple[str, ...]
    apertures: tuple[str, ...]
    focus_bounds: tuple[float, float]
    hysteresis_bounds: tuple[float, float]
    camera: str
    pixels: int
    pixel_m: float
    binnings: tuple[int, ...]
    max_electrons: int
    grating_period_m: float
    grating_bar_fraction: float
    crystal_d_m: float
    crystal_scatter_fraction: float
    priors: Mapping[str, float]
    noise: Mapping[str, float]
    sha256: str

    @property
    def half_camera_m(self) -> float:
        return self.pixels * self.pixel_m / 2

    def prior_sigma(self, key: str, nominal: Mapping[str, float]) -> float:
        if key == "half_width_mm":
            return self.priors["half_width_rel"] * nominal.get(key, 1.0)
        if key == "gain_mT_per_unit":
            return self.priors["deflector_gain_rel"] * nominal.get(key, 0.1)
        return self.priors[key]

    def parameter_keys(self, hidden: Mapping) -> tuple[tuple[str, str], ...]:
        """Keep lens and deflector order stable for the numerical solver."""
        names = [name for name in self.lenses + self.deflectors if name in hidden]
        names.extend(sorted(set(hidden) - set(names)))
        return tuple((name, key) for name in names for key in sorted(hidden[name]))

    def parameter_spec(self, col, *, hidden=None) -> list[tuple]:
        """Build prior coordinates from the public column API."""
        nominal = col.nominal()
        spec = []
        if hidden is None:
            hidden = col.hidden_parameters()
        for name, key in self.parameter_keys(hidden):
            sigma = float(self.prior_sigma(key, nominal[name]))
            if key == "hysteresis":
                low, high = self.hysteresis_bounds
                centre = (low + high) / 2
                lower, upper = (low - centre) / sigma, (high - centre) / sigma
                weight = 0.0
            else:
                centre = float(nominal[name].get(key, 1.0 if key == "gain" else 0.0))
                lower, upper, weight = -2.5, 2.5, 1.0
            spec.append((name, key, centre, sigma, lower, upper, weight))
        return spec


def _positive(value, key):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{key} must be a positive finite number")
    return float(value)


def _profile_data(path, seen=()):
    path = Path(path).resolve()
    if path in seen:
        raise ValueError("Circular profile inheritance")
    raw = path.read_bytes()
    data = yaml.safe_load(raw)
    if not isinstance(data, dict):
        raise ValueError("Invalid instrument profile fields")
    if "extends" not in data:
        return data, raw
    parent = data.pop("extends")
    if (not isinstance(parent, str) or Path(parent).name != parent
            or Path(parent).suffix not in (".yaml", ".yml")
            or (path.parent / parent).resolve().parent != path.parent):
        raise ValueError("extends must name a YAML profile in the same directory")
    base, origin = _profile_data(path.parent / parent, (*seen, path))
    for key, value in data.items():
        if isinstance(base.get(key), dict) and isinstance(value, dict):
            value = {**base[key], **value}
        base[key] = value
    return base, origin + b"\x00" + raw


def load_profile(path: Path = DEFAULT_PROFILE) -> InstrumentProfile:
    data, raw = _profile_data(path)
    expected = set(InstrumentProfile.__annotations__) - {"sha256"}
    if not isinstance(data, dict) or set(data) != expected:
        raise ValueError("Invalid instrument profile fields")
    for key in ("name", "camera", "design_file"):
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(f"Invalid {key}")
    design = (ROOT / data["design_file"]).resolve()
    if not design.is_relative_to(ROOT) or not design.is_file():
        raise ValueError("design_file must point to a public design in this repository")
    data["design_file"] = design
    names = set()
    for key in ("lenses", "deflectors", "apertures"):
        group = data[key]
        if not isinstance(group, list) or not group or not all(isinstance(n, str) and n for n in group):
            raise ValueError(f"Invalid {key}")
        if len(set(group)) != len(group) or names.intersection(group):
            raise ValueError(f"Duplicate element in {key}")
        names.update(group)
        data[key] = tuple(group)
    for key in ("pixels", "max_electrons"):
        if type(data[key]) is not int or data[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    bins = data["binnings"]
    if not isinstance(bins, list) or not bins or any(
        type(b) is not int or b <= 0 or data["pixels"] % b for b in bins
    ):
        raise ValueError("binnings must divide the detector width")
    data["binnings"] = tuple(bins)
    for key in ("ht_kv", "z_start_m", "pixel_m", "grating_period_m", "crystal_d_m",
                "grating_bar_fraction", "crystal_scatter_fraction"):
        data[key] = _positive(data[key], key)
        if key.endswith("_fraction") and data[key] > 1:
            raise ValueError(f"{key} must be at most one")
    for key in ("focus_bounds", "hysteresis_bounds"):
        bounds = data[key]
        if not isinstance(bounds, list) or len(bounds) != 2:
            raise ValueError(f"{key} requires two limits")
        lo, hi = (_positive(x, key) for x in bounds)
        if lo >= hi:
            raise ValueError(f"Invalid {key} ordering")
        data[key] = (lo, hi)
    for key, required in _REQUIRED_KEYS.items():
        group = data[key]
        if not isinstance(group, dict) or set(group) != required:
            raise ValueError(f"Invalid {key} fields")
        data[key] = MappingProxyType({k: _positive(v, k) for k, v in group.items()})
    return InstrumentProfile(**data, sha256=hashlib.sha256(raw).hexdigest())


def selected_profile_path() -> Path:
    """The CLI selects one profile before the optical modules are imported."""
    if os.environ.get("MIC_PROFILE_PATH"):
        return Path(os.environ["MIC_PROFILE_PATH"]).resolve()
    name = os.environ.get("MIC_PROFILE", DEFAULT_PROFILE.stem)
    path = (DEFAULT_PROFILE.parent / f"{name}.yaml").resolve()
    if not name or Path(name).name != name or path.parent != DEFAULT_PROFILE.parent:
        raise ValueError("MIC_PROFILE must name a YAML profile in profiles/")
    return path


PROFILE_PATH = selected_profile_path()
PROFILE = load_profile(PROFILE_PATH)
