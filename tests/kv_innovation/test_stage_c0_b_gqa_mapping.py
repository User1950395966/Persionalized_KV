import unittest

from src.kv_innovation.analysis.stage_c0_b import fixed_layer_blocks, validate_gqa_mapping
from src.kv_innovation.diagnostics.qk_hook_contract import QKObservationShape, validate_qwen_observation_shape


class StageC0BGQATest(unittest.TestCase):
    def test_qwen_mapping(self):
        mapping = validate_gqa_mapping(28, 4, 3584)
        self.assertEqual(mapping["head_dim"], 128)
        self.assertEqual(mapping["query_heads_per_kv_head"], 7)
        self.assertEqual(mapping["query_head_to_kv_head"], [0] * 7 + [1] * 7 + [2] * 7 + [3] * 7)

    def test_fixed_layer_blocks_cover_once(self):
        blocks = fixed_layer_blocks(28)
        flattened = blocks["early"] + blocks["middle"] + blocks["late"]
        self.assertEqual(flattened, list(range(28)))

    def test_hook_metadata_shape_contract(self):
        shape = QKObservationShape(1, 512, 28, 4, 128, 27)
        self.assertEqual(validate_qwen_observation_shape(shape)["mapping_status"], "PASS")


if __name__ == "__main__":
    unittest.main()
