"""
Scene-graph pickle I/O and optional Graphviz visualization helpers.
"""

import pickle
from pathlib import Path
from typing import Any, Union


class IgnoreWaypointUnpickler(pickle.Unpickler):
    """
    Unpickler for CARLA scene graphs saved with `IgnoreWaypointPickler`.
    Also transparently remaps legacy top-level `carla_sgg.*` classes to
    `graphpilot.carla_sgg.*`.
    """

    def persistent_load(self, pid: Any) -> Any:
        if pid == "please_ignore_me":
            return None
        raise pickle.UnpicklingError(f"Unsupported persistent id: {pid}")

    def find_class(self, module: str, name: str) -> Any:
        if module == "carla_sgg" or module.startswith("carla_sgg."):
            module = f"graphpilot.{module}"
        return super().find_class(module, name)


def load_scene_graph(sg_path: Union[str, Path]) -> Any:
    """Load a pickled CARLA scene graph (`nx.DiGraph` or `nx.MultiDiGraph`)."""
    with open(sg_path, "rb") as f:
        return IgnoreWaypointUnpickler(f).load()


def plot_graph(graph: Any, file_path: Union[str, Path], show: bool = False) -> None:
    """Export a NetworkX graph to PNG via `pydot` (and optionally display interactively)."""
    import networkx.drawing.nx_pydot as nx_pydot

    pydot_graph = nx_pydot.to_pydot(graph)
    pydot_graph.write_png(str(file_path))
    if show:
        from .carla_sgg.utils import get_live_viewer

        get_live_viewer().update(pydot_graph=pydot_graph)
