# Copyright Advanced Micro Devices, Inc.
# SPDX-License-Identifier: MIT

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from generate_test_sharding_matrix import build_matrix, SHARDS_PER_CONFIG


class BuildMatrixTest(unittest.TestCase):
    def test_default_shard_counts(self):
        matrix = build_matrix(["default", "distributed"], "one-gpu", "multi-gpu")
        default = [e for e in matrix["include"] if e["test_config"] == "default"]
        distributed = [
            e for e in matrix["include"] if e["test_config"] == "distributed"
        ]
        self.assertEqual(len(default), SHARDS_PER_CONFIG["default"])
        self.assertEqual({e["runs_on"] for e in default}, {"one-gpu"})
        self.assertEqual({e["runs_on"] for e in distributed}, {"multi-gpu"})

    def test_num_shards_override(self):
        matrix = build_matrix(["default", "inductor"], "one-gpu", "multi-gpu", 12)
        for config in ("default", "inductor"):
            entries = [e for e in matrix["include"] if e["test_config"] == config]
            self.assertEqual([e["shard"] for e in entries], list(range(1, 13)))
            self.assertEqual({e["num_shards"] for e in entries}, {12})


if __name__ == "__main__":
    unittest.main()
