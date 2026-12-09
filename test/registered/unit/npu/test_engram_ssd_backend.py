import unittest
from unittest.mock import Mock, patch

from sglang.srt.arg_groups.engram_config import EngramConfig
from sglang.srt.hardware_backend.npu.modules import engram_ssd
from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
    NPUCudaGraphBackend,
)


class SsdConfigTest(unittest.TestCase):
    def test_valid(self):
        config = EngramConfig.from_dict(self.options())
        self.assertEqual(config.ssd.model_revision, "revision")
        self.assertIsNone(config.pool)

    @staticmethod
    def options():
        return {
            "placement": "ssd",
            "ssd": {
                "manifest": "manifest.json",
                "connection": "connection.json",
                "model_revision": "revision",
            },
        }

    def test_reject_incompatible_routes(self):
        for changes in (
            {"placement": "cpu"},
            {"pool": {}},
            {"replication": "per_node"},
            {"lookup": "all_reduce"},
            {"group_size": 2},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                EngramConfig.from_dict(dict(self.options(), **changes))

    def test_required_and_unknown_fields(self):
        for bad in (
            {},
            {"manifest": "m", "connection": "c"},
            {"manifest": "", "connection": "c", "model_revision": "v"},
            {"manifest": "m", "connection": "c", "model_revision": "v", "write": True},
        ):
            with self.subTest(config=bad), self.assertRaises(ValueError):
                EngramConfig.from_dict({"placement": "ssd", "ssd": bad})

    def test_default_route_unchanged(self):
        self.assertEqual(EngramConfig.from_dict({}).placement, "gpu")
        self.assertIsNone(EngramConfig.from_dict({"placement": "cpu"}).ssd)

    def test_graph_replay_checks_before_returning_output(self):
        runner = NPUCudaGraphBackend.__new__(NPUCudaGraphBackend)
        runner._decode_runner = None
        graph = Mock()
        runner._graphs = {1: graph}
        runner._outputs = {1: "output"}
        session = Mock()
        session.check.side_effect = RuntimeError("SSD asynchronous error")
        with patch.object(engram_ssd, "_SESSION", session):
            with self.assertRaisesRegex(RuntimeError, "asynchronous"):
                runner.replay(1, None)
            graph.replay.assert_called_once()
            session.check.side_effect = None
            self.assertEqual(runner.replay(1, None), "output")


if __name__ == "__main__":
    unittest.main()
