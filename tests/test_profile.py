"""Instrument defaults and cache handling, independent of any calibration seed."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import yaml

from analytic import design, gun_map
from pipeline.v2.instrument_profile import DEFAULT_PROFILE, PROFILE, load_profile


class ProfileTest(unittest.TestCase):
    def test_public_parameters_determine_coordinates(self):
        column = Mock(spec=["nominal", "hidden_parameters"])
        column.hidden_parameters.return_value = {
            "c2_aperture": ["z_mm"],
            "gun_deflector": ["rotation_deg", "gain_mT_per_unit"],
            "c1_lens": ["hysteresis", "half_width_mm", "gain"],
        }
        column.nominal.return_value = {
            "c1_lens": {"half_width_mm": 4.0},
            "gun_deflector": {"gain_mT_per_unit": 0.1},
            "c2_aperture": {"z_mm": 123.0},
        }
        spec = PROFILE.parameter_spec(column)
        self.assertEqual([(n, k) for n, k, *_ in spec], [
            ("c1_lens", "gain"), ("c1_lens", "half_width_mm"),
            ("c1_lens", "hysteresis"), ("gun_deflector", "gain_mT_per_unit"),
            ("gun_deflector", "rotation_deg"), ("c2_aperture", "z_mm"),
        ])
        self.assertEqual(spec[0][2:], (1.0, 0.05, -2.5, 2.5, 1.0))
        self.assertEqual(spec[1][2:4], (4.0, 0.6))
        self.assertAlmostEqual(spec[2][2], 0.00275)
        self.assertAlmostEqual(spec[2][4], -1.125)
        self.assertAlmostEqual(spec[2][5], 1.125)
        self.assertEqual(spec[2][-1], 0.0)
        self.assertAlmostEqual(spec[3][3], 0.01)
        self.assertEqual(spec[-1][2:4], (123.0, 2.0))

    def test_titan_matches_public_scoring_priors(self):
        from pipeline.v2 import level3
        from tem_twin3.column_oracle import LENSES_ALL, DEFLECTORS_ALL
        from tem_twin3.column_oracle.score import prior_sigma

        hidden = {n: ["z_mm", "half_width_mm", "gain", "hysteresis"] for n in LENSES_ALL}
        hidden.update({n: ["z_mm", "rotation_deg", "gain_mT_per_unit"] for n in DEFLECTORS_ALL})
        hidden["c2_aperture"] = ["z_mm"]
        nominal = {n: {"z_mm": 950.0, "half_width_mm": 4.3, "gain_mT_per_unit": 0.1} for n in hidden}
        column = Mock(spec=["nominal", "hidden_parameters"])
        column.nominal.return_value = nominal
        column.hidden_parameters.return_value = hidden
        spec = level3.l3_param_spec(column)
        self.assertEqual([(n, k) for n, k, *_ in spec],
                         [(n, k) for n in hidden for k in sorted(hidden[n])])
        for name, key, _, sigma, *_ in spec:
            self.assertEqual(sigma, prior_sigma(key, nominal[name]))
        self.assertEqual(vars(level3.NoiseConfigL3()), PROFILE.noise)

    def test_alternate_profile_changes_cache_key(self):
        data = yaml.safe_load(DEFAULT_PROFILE.read_text())
        data["pixel_m"] *= 2
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "changed.yaml"
            path.write_text(yaml.safe_dump(data))
            changed = load_profile(path)
        self.assertEqual(changed.half_camera_m, 2 * PROFILE.half_camera_m)
        with patch.object(design, "PROFILE", changed):
            self.assertNotEqual(design.cache_path(design._dependencies()), design.CACHE)
        self.assertNotEqual(design.CACHE, gun_map.CACHE)

    def test_invalid_profiles_fail_early(self):
        data = yaml.safe_load(DEFAULT_PROFILE.read_text())
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.yaml"
            for key, value in [("pixels", True), ("binnings", [3]), ("pixel_m", float("nan")),
                               ("focus_bounds", [2, 1]), ("lenses", ["c1_lens", "c1_lens"]),
                               ("noise", {"curr_rel": 0.1}), ("priors", {})]:
                with self.subTest(key=key):
                    path.write_text(yaml.safe_dump({**data, key: value}))
                    with self.assertRaises(ValueError):
                        load_profile(path)

    def test_caches_validate_contents_and_rebuild(self):
        with TemporaryDirectory() as tmp:
            for module, name in [(design, "compute"), (gun_map, "build_map")]:
                path = Path(tmp) / module.CACHE.name
                value = {"calibration": [1.0]}
                with patch.object(module, "CACHE", path), patch.object(module, name, return_value=value) as build:
                    self.assertEqual(module.load(), value)
                    self.assertEqual(module.cache_status()["status"], "verified")
                    build.assert_called_once_with()
                    record = json.loads(path.read_text())
                    for corrupt in ["{", json.dumps({**record, "inputs": "stale"}),
                                    json.dumps({**record, "design": {}})]:
                        path.write_text(corrupt)
                        build.reset_mock()
                        self.assertEqual(module.load(), value)
                        build.assert_called_once_with()
