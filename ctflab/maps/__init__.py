"""Static, per-layout map analysis shared by all policies.

Use `map_data_for(layout)`: it builds the graph and topology once per maze and caches them.
The cache holds only static layout data, so sharing it between teams is allowed (ADR-0001).
"""

from __future__ import annotations

from typing import Dict, FrozenSet, NamedTuple, Tuple

from ctflab.core.observation import LayoutInfo
from ctflab.core.types import Position
from ctflab.maps.graph import UNREACHABLE, MazeGraph
from ctflab.maps.topology import Topology, analyze

__all__ = ["UNREACHABLE", "MapData", "MazeGraph", "Topology", "map_data_for"]

_CACHE_LIMIT = 8  # a process plays one maze at a time; keep a few for test suites


class MapData(NamedTuple):
    graph: MazeGraph
    topology: Topology
    red_graph: MazeGraph  # the red side alone: distances for agents that must not cross the border
    blue_graph: MazeGraph

    def home_graph(self, is_red: bool) -> MazeGraph:
        return self.red_graph if is_red else self.blue_graph


_cache: Dict[Tuple[int, int, FrozenSet[Position]], MapData] = {}


def map_data_for(layout: LayoutInfo) -> MapData:
    key = (layout.width, layout.height, layout.walls)
    data = _cache.get(key)
    if data is None:
        graph = MazeGraph(layout.width, layout.height, layout.walls)
        topology = analyze(graph)
        red = MazeGraph(layout.width, layout.height, layout.walls | topology.blue_cells)
        blue = MazeGraph(layout.width, layout.height, layout.walls | topology.red_cells)
        data = MapData(graph, topology, red, blue)
        if len(_cache) >= _CACHE_LIMIT:
            _cache.pop(next(iter(_cache)))
        _cache[key] = data
    return data
