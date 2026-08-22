import unittest

from src.kv_innovation.analysis.retention import H2O, STREAMING, prompt_end_layouts, region_retention_rows


class RetentionTests(unittest.TestCase):
  def test_streaming_prompt_end_uses_prefill_last_token(self):
    trace = {
        "policy": STREAMING,
        "prompt_token_ids": [1, 2, 3, 4, 5],
        "position_trace": [
            {"logical_position": 4, "retained_positions": [0, 3, 4], "sink_positions": [0], "recent_positions": [3, 4]},
            {"logical_position": 5, "retained_positions": [0, 4, 5], "sink_positions": [0], "recent_positions": [4, 5]},
        ],
    }
    layouts, extra = prompt_end_layouts(trace, STREAMING, 5, 3)
    self.assertEqual(layouts, [{0, 3, 4}])
    self.assertEqual(extra, {"sink_positions": [0], "recent_positions": [3, 4]})


  def test_h2o_preserves_112_layouts(self):
    heads = [
        {"layer": layer, "kv_head": head, "evicted_positions": [0, 1]}
        for layer in range(28) for head in range(4)
    ]
    trace = {
        "policy": H2O,
        "prompt_token_ids": [1, 2, 3, 4, 5],
        "h2o_retention_events": [{"logical_position": 4, "phase": "initial_prefill_selection", "heads": heads}],
    }
    layouts, _ = prompt_end_layouts(trace, H2O, 5, 3)
    self.assertEqual(len(layouts), 112)
    self.assertTrue(all(layout == {2, 3, 4} for layout in layouts))


  def test_fractional_region_retention_metrics(self):
    weights = {"A": [1.0, 0.5, 0.0], "B": [0.0, 0.5, 1.0]}
    rows = {row["region"]: row for row in region_retention_rows(weights, [{0, 1}], 3)}
    self.assertEqual(rows["A"]["region_token_count"], 1.5)
    self.assertEqual(rows["A"]["region_retained_count"], 1.5)
    self.assertEqual(rows["B"]["region_retained_count"], 0.5)
    self.assertGreater(rows["A"]["region_retention_enrichment"], 1.0)
