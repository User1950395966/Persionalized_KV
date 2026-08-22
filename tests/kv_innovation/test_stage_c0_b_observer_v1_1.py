import unittest

import torch

from src.kv_innovation.diagnostics.qk_observer_v1_1 import (
    _base_bounds,
    _normalized_mass,
    _regroup_bounds,
    _token_page_bounds,
)


class StageC0BObserverV11Test(unittest.TestCase):
    def test_real_runtime_rank_contract(self):
        query = torch.tensor([
            [[1.0, -2.0], [0.5, 1.0]],
            [[-1.0, 2.0], [2.0, 0.25]],
        ])
        key_min = torch.tensor([[-1.0, -3.0], [0.0, -2.0], [1.0, 0.0]])
        key_max = torch.tensor([[2.0, 4.0], [3.0, 1.0], [2.0, 5.0]])
        scores = _token_page_bounds(query, key_min, key_max, chunk_size=1)
        self.assertEqual(tuple(scores.shape), (2, 2, 3))
        self.assertEqual(float(scores[0, 0, 0]), 8.0)
        self.assertTrue(torch.isfinite(scores).all())

    def test_rank_mismatch_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, "TOKEN_PAGE_BOUND_RANK_MISMATCH"):
            _token_page_bounds(torch.ones(2, 3, 4), torch.ones(1, 2, 4), torch.ones(1, 2, 4))

    def test_base_bound_and_regroup_shapes(self):
        keys = torch.arange(4 * 35 * 8, dtype=torch.float32).reshape(4, 35, 8)
        key_min, key_max = _base_bounds(keys, 16)
        self.assertEqual(tuple(key_min.shape), (4, 3, 8))
        by_32_min, by_32_max = _regroup_bounds(key_min, key_max, 2)
        self.assertEqual(tuple(by_32_min.shape), (4, 2, 8))
        self.assertTrue(torch.all(by_32_min <= by_32_max))

    def test_group_mass_is_finite_and_normalized(self):
        raw = torch.tensor([[1.0, -2.0, 4.0], [3.0, 1.0, -1.0]])
        mass = _normalized_mass(raw)
        self.assertTrue(torch.isfinite(mass).all())
        self.assertTrue(torch.all(mass >= 0))
        self.assertTrue(torch.allclose(mass.sum(dim=-1), torch.ones(2), atol=1e-6, rtol=0))
        self.assertAlmostEqual(float(mass[0].sum()), 1.0, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
