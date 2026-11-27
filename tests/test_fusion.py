"""Regression tests for the frozen-evidence fusion pilot."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'Code'))
from fusion_model import ResidualFusionNet, fusion_loss
from train_fusion import THRESHOLDS, add_histogram, choose_thresholds, select
from instance_segmentation import rfdetr_confidence_map


class FusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_initial_predictions_preserve_baseline(self):
        model = ResidualFusionNet().eval()
        inputs = torch.rand(2, 10, 32, 48)
        with torch.no_grad():
            actual = model(inputs)
        torch.testing.assert_close(actual, torch.logit(inputs[:, 6:8].clamp(1e-4, 1 - 1e-4)), rtol=0, atol=0)

    def test_correction_head_receives_finite_gradients(self):
        torch.manual_seed(50)
        model = ResidualFusionNet()
        inputs = torch.rand(2, 10, 32, 32)
        target = torch.zeros(2, 2, 32, 32)
        target[:, :, 8:16, 8:16] = 1
        loss = fusion_loss(model(inputs), target, torch.ones(2, 1, 1))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(model.output.weight.grad).all())
        self.assertGreater(float(model.output.weight.grad.abs().sum()), 0)

    def test_invalid_channel_count_rejected(self):
        with self.assertRaisesRegex(ValueError, '10'):
            ResidualFusionNet()(torch.rand(1, 8, 32, 32))

    def test_threshold_histograms_match_native_pixel_counts(self):
        rng = np.random.default_rng(50)
        scores = rng.random((2, 8, 8)).astype(np.float32)
        scores[:, 0, 0] = .5  # Exact-threshold equality must match >= scoring.
        labels = rng.random((2, 8, 8)) > .7
        histogram = np.zeros((2, 2, len(THRESHOLDS) + 1), np.int64)
        add_histogram(histogram, scores, labels)
        chosen = choose_thresholds(histogram)
        for direction in range(2):
            f1_scores = []
            for index, threshold in enumerate(THRESHOLDS):
                predicted = scores[direction] >= threshold
                tp = np.count_nonzero(predicted & labels[direction])
                fp = np.count_nonzero(predicted & ~labels[direction])
                fn = np.count_nonzero(~predicted & labels[direction])
                self.assertEqual(histogram[direction, 1, index + 1:].sum(), tp)
                self.assertEqual(histogram[direction, 0, index + 1:].sum(), fp)
                f1_scores.append(2 * tp / max(1, 2 * tp + fp + fn))
            best = max(range(len(THRESHOLDS)), key=lambda i: (f1_scores[i], -abs(float(THRESHOLDS[i]) - .5)))
            self.assertEqual(chosen[direction], float(THRESHOLDS[best]))

    def test_validation_selection_is_disjoint_and_reproducible(self):
        def index(_dataset, split):
            return list(range(100 if split == 'train' else 20)), {}, None
        with patch('train_fusion.index_split', side_effect=index):
            first = select(Path('/unused'), 10, 5, 5, 50)
            second = select(Path('/unused'), 10, 5, 5, 50)
        self.assertEqual(first, second)
        self.assertFalse(set(first['calibration']) & set(first['evaluation']))

    def test_rfdetr_confidence_map_keeps_continuous_query_evidence(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.anchor = torch.nn.Parameter(torch.zeros(1))
                self.config = type('Config', (), {'id2label': {0: 'building'}})()
            def forward(self, **kwargs):
                output = type('Output', (), {})()
                output.logits = torch.logit(torch.tensor([[[.4], [.3]]]))
                output.pred_masks = torch.logit(torch.tensor([[[[.8, .8], [.8, .8]], [[.9, .9], [.9, .9]]]]))
                return output
        class Batch(dict):
            def to(self, device):
                return self
        result = rfdetr_confidence_map(None, lambda **kwargs: Batch(), Model(), 4)
        np.testing.assert_allclose(result, .32, atol=1e-6)
        self.assertEqual(result.shape, (4, 4))


if __name__ == '__main__':
    unittest.main()
