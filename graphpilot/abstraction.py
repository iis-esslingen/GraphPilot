"""
Scene-graph abstraction levels (Full, Road-Level, Actor-Only) and noise corruption.
"""

import copy
import random
from copy import deepcopy
from typing import Any, Dict, Optional, Tuple

from .vocab import NOISE_PRESETS


def to_serialisable(g: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize node IDs and link endpoints to strings."""
    out = {"nodes": [], "links": []}
    for n in g["nodes"]:
        out["nodes"].append(
            {
                "base_class": n["base_class"],
                "id": str(n["id"]),
            }
        )
    for l in g["links"]:
        out["links"].append(
            {
                "source": str(l["source"]),
                "target": str(l["target"]),
                "labels": l["labels"],
            }
        )
    return out


def slim_graph(original: Dict[str, Any], drop_lane_lane_rels: bool = False) -> Dict[str, Any]:
    """
    Convert a NetworkX `node_link_data` dict into a compact schema with:
      - `nodes`: `[{"base_class": ..., "id": ...}, ...]`
      - `links`: `[{"source": ..., "target": ..., "labels": [...]}, ...]`
    where multi-edges between the same `(source, target)` pair are merged.
    """
    sg = deepcopy(original)

    nodes_in = deepcopy(original["nodes"])
    for n in nodes_in:
        if "base_class" not in n:
            n["base_class"] = n["id"]

    sg["nodes"] = [{"base_class": n["base_class"], "id": n["id"]} for n in nodes_in]
    node_class = {n["id"]: n["base_class"] for n in nodes_in}

    merged = {}
    for link in original["links"]:
        src, tgt = link["source"], link["target"]
        if (
            drop_lane_lane_rels
            and node_class.get(src) == "lane"
            and node_class.get(tgt) == "lane"
        ):
            continue
        merged.setdefault((src, tgt), set()).add(link["label"])

    sg["links"] = [
        {"source": src, "target": tgt, "labels": sorted(list(lbls))}
        for (src, tgt), lbls in merged.items()
    ]

    for k in ("directed", "multigraph", "graph"):
        sg.pop(k, None)

    return sg


def collapse_lanes_to_roads(
    G: Any,
    label_key: str = "label",
    drop_self_loops: bool = True,
    deduplicate: bool = True,
    keep_lane_lane_topology: bool = False,
) -> Tuple[Any, Dict[Any, Any]]:
    """
    Road-Level abstraction (Paper Sec. 3.1):
    Collapse `lane` nodes into their parent `road` nodes, rewiring incident edges
    while dropping lane-internal topology such as `laneChange`.
    """
    import networkx as nx

    if not isinstance(G, nx.MultiDiGraph):
        raise TypeError("Expected a networkx.MultiDiGraph")

    lane_nodes = [n for n, a in G.nodes(data=True) if a.get("base_class") == "lane"]
    lane_to_road = {}

    for lane in lane_nodes:
        parent_roads = [
            v
            for _, v, d in G.out_edges(lane, data=True)
            if (d.get(label_key) == "isIn") and (G.nodes[v].get("base_class") == "road")
        ]
        if len(parent_roads) == 0:
            continue
        lane_to_road[lane] = parent_roads[0]

    H = nx.MultiDiGraph()
    for n, attrs in G.nodes(data=True):
        if n not in lane_nodes:
            H.add_node(n, **attrs)

    def map_node(n: Any) -> Any:
        return lane_to_road.get(n, n)

    seen = set()

    def maybe_add_edge(u: Any, v: Any, attrs: Dict[str, Any]) -> None:
        if drop_self_loops and (u == v):
            return
        if deduplicate:
            label_val = attrs.get(label_key)
            sig_items = tuple(sorted((k, repr(val)) for k, val in attrs.items()))
            sig = (u, v, label_val, sig_items)
            if sig in seen:
                return
            seen.add(sig)
        H.add_edge(u, v, **attrs)

    for u, v, _key, attrs in G.edges(keys=True, data=True):
        label_val = attrs.get(label_key)
        u_m = map_node(u)
        v_m = map_node(v)

        if (
            (u in lane_nodes)
            and (G.nodes.get(v, {}).get("base_class") == "road")
            and (label_val == "isIn")
        ):
            continue

        if (u in lane_nodes) and (v in lane_nodes):
            if not keep_lane_lane_topology:
                if label_val == "travelsTo" and u_m != v_m:
                    maybe_add_edge(u_m, v_m, dict(attrs))
                continue
            else:
                maybe_add_edge(u_m, v_m, dict(attrs))
                continue

        maybe_add_edge(u_m, v_m, dict(attrs))

    return H, lane_to_road


def abstract_structural_object_nodes(G: Any) -> Any:
    """
    Actor-Only abstraction (Paper Sec. 3.1):
    Keep only traffic actors (ego, vehicles, cyclists, pedestrians) and their
    direct pairwise relations, eliminating all structural and traffic-object nodes.
    """
    actor_types = {
        "ego",
        "car",
        "van",
        "taxi",
        "electric",
        "truck",
        "bus",
        "emergency",
        "motorcycle",
        "bicycle",
        "person",
        "pedestrian",
    }
    actor_nodes = [
        n for n, a in G.nodes(data=True) if a.get("base_class") in actor_types
    ]
    return G.subgraph(actor_nodes).copy()


def drop_edges_into_ego(G: Any) -> Any:
    """Return a copy of `G` with inbound edges `(u -> ego)` removed."""
    import networkx as nx

    ego_nodes = {n for n, a in G.nodes(data=True) if a.get("base_class") == "ego"}
    if "ego" in G:
        ego_nodes.add("ego")
    if not ego_nodes:
        return G.copy()

    H = G.copy()
    if isinstance(G, nx.MultiDiGraph):
        to_remove = [
            (u, v, k)
            for u, v, k in G.edges(keys=True)
            if v in ego_nodes and u not in ego_nodes
        ]
    else:
        to_remove = [(u, v) for u, v in G.edges() if v in ego_nodes and u not in ego_nodes]
    H.remove_edges_from(to_remove)
    return H


def corrupt_scene_graph(
    sg: Dict[str, Any],
    dropout_rate: float = 0.4,
    noise_rate: float = 0.2,
    preset: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Apply systematic corruption to a slim scene-graph dict (Paper Sec. 8.3):
      1. Drop non-ego nodes and edges with probability `dropout_rate`
      2. Flip semantic node classes and relation labels with probability `noise_rate`
      3. Maintain identifier consistency when node classes flip.

    If `preset` is provided (`"none"`, `"soft"`, `"medium"`, `"heavy"`), overrides
    `dropout_rate` and `noise_rate` with the paper's corruption levels.
    """
    if preset is not None:
        key = preset.strip().lower()
        if key not in NOISE_PRESETS:
            raise ValueError(f"Unknown noise preset {preset!r}; expected one of {list(NOISE_PRESETS)}")
        dropout_rate, noise_rate = NOISE_PRESETS[key]
        if dropout_rate == 0.0 and noise_rate == 0.0:
            return copy.deepcopy(sg)

    sg_noisy = copy.deepcopy(sg)

    node_vocab = [
        "car",
        "van",
        "taxi",
        "electric",
        "truck",
        "bus",
        "emergency",
        "motorcycle",
        "bicycle",
        "person",
    ]
    rel_vocab = [
        "inDFrontOf",
        "inSFrontOf",
        "atDRearOf",
        "atSRearOf",
        "toLeftOf",
        "toRightOf",
        "near_coll",
        "super_near",
        "very_near",
        "near",
        "visible",
        "safety_hazard",
    ]

    id_mapping = {}
    new_nodes = []
    temp_id_counters = {cls: 900 for cls in node_vocab}

    # 1. Node corruption
    for node in sg_noisy["nodes"]:
        old_id = node.get("id", "")
        base_cls = node.get("base_class", "")

        if old_id == "ego" or base_cls == "ego":
            id_mapping[old_id] = old_id
            new_nodes.append(node)
            continue

        if random.random() < dropout_rate:
            continue

        if random.random() < noise_rate:
            candidates = [c for c in node_vocab if c != base_cls]
            if candidates:
                new_cls = random.choice(candidates)
                node["base_class"] = new_cls
                temp_id_counters[new_cls] += 1
                new_id = f"{new_cls}_{temp_id_counters[new_cls]}"
                node["id"] = new_id
                id_mapping[old_id] = new_id
            else:
                id_mapping[old_id] = old_id
        else:
            id_mapping[old_id] = old_id

        new_nodes.append(node)

    sg_noisy["nodes"] = new_nodes

    # 2. Edge corruption
    new_links = []
    for link in sg_noisy["links"]:
        old_source = link.get("source")
        old_target = link.get("target")

        if old_source not in id_mapping or old_target not in id_mapping:
            continue

        link["source"] = id_mapping[old_source]
        link["target"] = id_mapping[old_target]

        if random.random() < dropout_rate:
            continue

        new_labels = []
        for lbl in link.get("labels", []):
            if random.random() < noise_rate:
                candidates = [r for r in rel_vocab if r != lbl]
                new_labels.append(random.choice(candidates) if candidates else lbl)
            else:
                new_labels.append(lbl)

        if new_labels:
            link["labels"] = new_labels
            new_links.append(link)

    sg_noisy["links"] = new_links
    return sg_noisy
