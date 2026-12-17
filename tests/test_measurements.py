"""Public camera metadata and shared measurement extraction."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

from pipeline.v2.instrument_profile import DEFAULT_PROFILE, PROFILE, selected_profile_path
from pipeline.v2.measurements import CameraFrame


class FrameTest(unittest.TestCase):
    def setUp(self):
        image = np.zeros((8, 8))
        image[3:5, 3:5] = 50.
        self.frame = CameraFrame.from_snapshot(dict(image=image, pixel_size_m=5e-5, electrons=200))

    def test_blank_uses_observed_scale_and_flux(self):
        row = self.frame.blank()
        np.testing.assert_allclose(row["blank"], [0, 0, np.log(5e-5)], atol=1e-14)
        self.assertEqual(row["capture"], 1.)
        self.assertEqual(row["detected"], 200)
        self.assertEqual(row["half"], 2e-4)
        self.assertNotEqual(row["px"], PROFILE.pixel_m)

    def test_degenerate_spot_keeps_capture_and_reports_rejection(self):
        callback = Mock()
        self.frame.image[:] = 0
        self.frame.image[0, 0] = 200
        row = self.frame.blank(callback)
        self.assertIsNone(row["blank"])
        callback.assert_called_once()
        self.assertEqual(row["detected"], 200)
        self.frame.image[0, 0] = 100
        self.assertIsNone(self.frame.blank(callback)["blank"])
        callback.assert_called_once()

    def test_extractors_receive_binned_pixel_size_and_electrons(self):
        extract = Mock()
        self.frame.diffraction(extract)
        extract.assert_called_once_with(self.frame.image, 5e-5)
        extract.reset_mock()
        self.frame.grating(extract, [], [], {}, undeflected=False)
        extract.assert_called_once_with(self.frame.image, 5e-5, 200., [], [], {}, undeflected=False)

    def test_profile_selection_confined_to_profiles(self):
        with patch.dict(os.environ, MIC_PROFILE="titan_3217"):
            self.assertEqual(selected_profile_path(), DEFAULT_PROFILE)
        with patch.dict(os.environ, MIC_PROFILE="../other"):
            with self.assertRaises(ValueError):
                selected_profile_path()
