"""Regression checks for mask semantics, cached scoring, and worker failures."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Code'))
from dataset import index_split, read_rgb
from directional import ChangeFormerWorker
from footprint_baseline import cache_valid, score
from footprint_voting import DIRECTIONS, VISIBLE_DATE, sweep_instances
from metrics import PixelMetrics
from run_utils import write_json


class PipelineTests(unittest.TestCase):
    def test_date_order_matches_s2looking(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            for folder in ('Image1', 'Image2', 'label', 'label1', 'label2'):
                directory = root / 'val' / folder
                directory.mkdir(parents=True)
                Image.new('RGB', (4, 4), 'red' if folder == 'Image1' else 'blue').save(directory / '1.png')
            sample = index_split(root, 'val')[0][0]
            self.assertEqual(read_rgb(sample.before).getpixel((0, 0)), (0, 0, 255))
            self.assertEqual(read_rgb(sample.after).getpixel((0, 0)), (255, 0, 0))
            self.assertEqual([VISIBLE_DATE[name] for name in DIRECTIONS], ['after', 'before'])

    def test_whole_instance_and_exact_cutoff(self):
        building = np.ones((2, 5), bool)
        change = building.copy()
        change.ravel()[7:] = False
        _, accepted, _, _ = sweep_instances(change, [(1, building)], (70,))
        np.testing.assert_array_equal(accepted[70], building)
        change.ravel()[6] = False
        _, rejected, _, _ = sweep_instances(change, [(1, building)], (70,))
        self.assertFalse(rejected[70].any())

    def test_instance_grid_mismatch_rejected(self):
        with self.assertRaises(ValueError):
            sweep_instances(np.zeros((4, 4), bool), [(1, np.ones((2, 2), bool))], (70,))

    def test_scoring_uses_separate_directional_and_binary_labels(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'masks').mkdir()
            write_json(directory / 'config.json', {'sample_ids': ['1'], 'split': 'val', 'seed': 50})
            write_json(directory / 'ready.json', {'status': 'completed'})
            prediction = np.zeros((2, 8, 8), bool)
            prediction[0, 2:4, 2:4] = True
            reference = prediction.copy()
            binary = np.zeros((8, 8), bool)
            np.savez_compressed(directory / 'masks/1.npz', original=prediction,
                                reference=reference, binary_reference=binary,
                                **{str(c): prediction for c in (70, 50, 40)})
            write_json(directory / 'masks/1.json', {})
            self.assertTrue(cache_valid(directory, '1'))
            score(directory, (70, 50, 40))
            result = json.loads((directory / 'summary.json').read_text())['coverage_metrics']['70']
            self.assertEqual(result['construction']['changed_f1'], 1)
            self.assertEqual(result['binary_union']['changed_f1'], 0)
            self.assertEqual(result['binary_union']['false_pixels'], 4)
            (directory / 'masks/1.json').unlink()
            self.assertFalse(cache_valid(directory, '1'))

    def test_corrupt_cache_not_reused(self):
        with TemporaryDirectory() as temporary:
            directory = Path(temporary)
            (directory / 'masks').mkdir()
            write_json(directory / 'masks/1.json', {})
            (directory / 'masks/1.npz').write_bytes(b'partial write')
            self.assertFalse(cache_valid(directory, '1'))

    def test_worker_exit_reports_failure(self):
        with TemporaryDirectory() as temporary:
            log = Path(temporary) / 'log'
            log.write_text('model initialization failed\n')
            with log.open() as stream:
                worker = ChangeFormerWorker(Mock(poll=lambda: 2), Path(temporary), stream)
                with self.assertRaisesRegex(ValueError, 'model initialization failed'):
                    worker.wait_for('ready.json', 1)

    def test_worker_timeout_and_grid_validation(self):
        with TemporaryDirectory() as temporary:
            worker = ChangeFormerWorker(Mock(poll=lambda: None), Path(temporary), None)
            with self.assertRaisesRegex(ValueError, 'timed out'):
                worker.wait_for('ready.json', 0)
            with self.assertRaisesRegex(ValueError, 'pixel grid'):
                worker.predict_masks(Image.new('RGB', (4, 4)), Image.new('RGB', (8, 8)))

    def test_known_confusion_counts(self):
        meter = PixelMetrics()
        meter.update(np.array([[True, True], [False, False]]), np.array([[True, False], [True, False]]))
        metrics = meter.compute()
        self.assertEqual(metrics['changed_f1'], 0.5)
        self.assertAlmostEqual(metrics['iou'], 1 / 3)


if __name__ == '__main__':
    unittest.main()
