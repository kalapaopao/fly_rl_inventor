"""Check the preview's JSON observation and UI label without rendering a scene."""
import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parent.parent.parent
for _p in (_REPO_ROOT, _REPO_ROOT / 'sim', _REPO_ROOT / 'rl', _REPO_ROOT / 'ui', _REPO_ROOT / 'scripts'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from front_camera_preview import preview_label, preview_observation
from green_light_detector import GreenLightDetector


class PreviewCheck(unittest.TestCase):
    def setUp(self):
        self.detector = GreenLightDetector()
        self.frame = np.zeros((80, 80, 3), dtype=np.uint8)

    def observe(self, due=True):
        result = preview_observation({'rgb': self.frame, 'detection_due': due}, self.detector)
        return json.loads(json.dumps(result))

    def test_checked_empty(self):
        result = self.observe()
        self.assertFalse(result['detected'])
        self.assertEqual(result['status'], 'not_detected')
        self.assertEqual(preview_label(result), 'NO GREEN CANDIDATE')

    def test_shape_is_not_confirmed(self):
        self.frame[20:29, 20:29, 1] = 255
        result = self.observe()
        self.assertTrue(result['detected'])
        self.assertEqual(result['status'], 'green_candidate')
        self.assertTrue(preview_label(result).startswith('GREEN CANDIDATE '))

    def test_skipped(self):
        with patch.object(self.detector, 'detect', side_effect=AssertionError('unexpected detection')):
            result = self.observe(False)
        self.assertTrue(result['skipped'])
        self.assertFalse(result['detected'])
        self.assertEqual(result['status'], 'skipped')
        self.assertEqual(preview_label(result), 'NOT SAMPLED FOR DETECTION')

    def test_disabled(self):
        self.detector.config['enabled'] = False
        result = self.observe()
        self.assertFalse(result['detected'])
        self.assertEqual(result['status'], 'disabled')
        self.assertEqual(preview_label(result), 'DETECTOR OFF')


if __name__ == '__main__':
    unittest.main()
