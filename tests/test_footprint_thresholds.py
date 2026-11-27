"""Exercise selectable footprint overlap through the real review subprocess."""
import argparse
from collections import OrderedDict
from pathlib import Path
import sys
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Code'))
from footprint_baseline import configure_parser
from footprint_voting import validate_coverage, vote_instances
from reviewer import Reviewer
from reviewer_images import png_data


class ThresholdTests(unittest.TestCase):
    def test_cutoffs_use_building_area_and_include_exact_boundary(self):
        building = np.ones((10, 10), bool)
        change = np.zeros_like(building)
        change.flat[:30] = True
        for cutoff in (70, 50, 40, 30):
            _, marked, rows, _ = vote_instances(change, [(1, building)], cutoff)
            self.assertEqual(int(marked.sum()), 100 if cutoff == 30 else 0)
            self.assertEqual(rows[0]['accepted'], cutoff == 30)

    def test_invalid_coverage_rejected(self):
        for cutoff in (True, '50', 50., None, 0, 100):
            with self.subTest(cutoff=cutoff), self.assertRaises(ValueError):
                validate_coverage(cutoff)

    def test_benchmark_accepts_new_coverage(self):
        parser = configure_parser(argparse.ArgumentParser())
        self.assertEqual(parser.parse_args(['--coverage', '50', '40', '30']).coverage, [50, 40, 30])

    def test_api_to_subprocess_uses_selected_coverage_and_preserves_default(self):
        ids = np.zeros((32, 32), np.uint8)
        change = np.zeros_like(ids, bool)
        boxes = [(slice(1, 11), slice(1, 11)), (slice(1, 11), slice(12, 22)),
                 (slice(12, 22), slice(1, 11))]
        for identity, (box, overlap) in enumerate(zip(boxes, (35, 45, 55)), 1):
            ids[box] = identity
            pixels = np.zeros((10, 10), bool)
            pixels.flat[:overlap] = True
            change[box] = pixels
        masks = np.stack([change, change])
        service = Reviewer.__new__(Reviewer)
        service.default_run = None
        service.device = 'cpu'
        service.cache = OrderedDict()
        service.select_run = lambda *_: type('Predictor', (), {'predict_masks': lambda _self, *_images: masks})()
        encoded = lambda image: png_data(image).split(',', 1)[1]
        image = encoded(Image.new('RGB', (32, 32), (40, 50, 60)))
        instances = encoded(Image.fromarray(ids))
        payload = {'model_id': 'changeformer_footprints', 'run_id': 'directional-pair',
                   'before': image, 'after': image, 'before_instances': instances, 'after_instances': instances}
        for cutoff, expected_area in ((70, 0), (50, 100), (40, 200), (30, 300)):
            with self.subTest(cutoff=cutoff):
                body = dict(payload)
                if cutoff != 70:
                    body['footprint_coverage_percent'] = cutoff
                result = service.analyze(body)
                self.assertEqual(result['footprints']['threshold_percent'], cutoff)
                refined = service.cache[result['token']][3]['refined']
                self.assertEqual(refined.sum(axis=(1, 2)).tolist(), [expected_area, expected_area])
                for direction in result['footprints']['decisions']:
                    self.assertEqual(direction['threshold_percent'], cutoff)
                    self.assertEqual(direction['source'], 'Supplied building instances')
                self.assertEqual(int(service.cache[result['token']][0].sum()), 270)
        with self.assertRaises(ValueError):
            service.analyze({**payload, 'footprint_coverage_percent': 35})


if __name__ == '__main__':
    unittest.main()
