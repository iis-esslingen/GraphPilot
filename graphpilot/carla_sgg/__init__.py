"""
CARLA Scene Graph Generator (`carla_sgg`), adapted from Woodlief et al. (ICSE-Companion 2025)
with GraphPilot's hierarchical junction/road/lane multigraph construction (`process_to_junction_rsv2`).
"""

from typing import Any

__all__ = ["SGG", "process_to_junction_rsv2"]


def __getattr__(name: str) -> Any:
    if name == "SGG":
        from .sgg import SGG

        return SGG
    if name == "process_to_junction_rsv2":
        from .sgg_abstractor import process_to_junction_rsv2

        return process_to_junction_rsv2
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
