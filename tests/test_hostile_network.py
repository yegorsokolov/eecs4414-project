"""Tests for the hostile-community subgraph in src/hostile_network.py."""
import unittest

import pandas as pd

from src.hostile_network import hostile_subgraph


class HostileSubgraphTests(unittest.TestCase):
    def test_top_nodes_and_edge_threshold(self):
        rows = [("a", "b", -1)] * 5 + [("a", "c", -1)] * 2 + [("c", "b", 1)] * 9 + [("d", "e", -1)]
        df = pd.DataFrame(rows, columns=["src", "dst", "sign"])
        nodes, sent, recv, pairs = hostile_subgraph(df, top=3, min_links=3)
        self.assertEqual(nodes, ["a", "b", "c"])       # negative degree 7, 5, 2
        self.assertEqual((sent["a"], recv["b"]), (7, 5))
        self.assertEqual(pairs.to_dict("records"), [{"src": "a", "dst": "b", "links": 5}])


if __name__ == "__main__":
    unittest.main()
