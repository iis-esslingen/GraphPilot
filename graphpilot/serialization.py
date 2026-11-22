"""
Scene-graph serialization formats (Paper Sec. 3.2 & Sec. 4.5):
  - Text (`scene_graph_to_prompt_short`, `scene_graph_to_prompt`, `scene_graph_to_text_v3`,
    `parse_scenegraph_text_to_structured`)
  - JSON (`json_to_string`)
  - YAML (`scene_graph_to_yaml`)
  - Free-form prose (`scene_graph_to_unstructured_text`)
"""

import copy
import json
import random
import re
from collections import defaultdict
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

from .vocab import (
    ACTOR_CLASSES_V3,
    PRED_ORDER_READABLE,
    PRED_ORDER_TOKEN,
    RELATION_READABLE,
    STRUCTURAL_CLASSES_V3,
)


# =============================================================================
# 1. Relation & Graph Normalization Helpers
# =============================================================================


def readable_relation(rel: str) -> str:
    """Return human-readable relation text; fall back to raw label if unknown."""
    return RELATION_READABLE.get(rel, rel)


def replace_relations(scene_graph_dict: Dict[str, Any]) -> Dict[str, Any]:
    """Replace internal relation tokens with human-readable phrases in `links`."""
    out = dict(scene_graph_dict)
    out["links"] = []
    for link in scene_graph_dict.get("links", []):
        link_copy = dict(link)
        labels = link.get("labels", [])
        link_copy["labels"] = [RELATION_READABLE.get(l, l) for l in labels]
        out["links"].append(link_copy)
    return out


def stringify_graph_ids(graph: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deep-copied graph dict where `id`, `source`, and `target` are strings."""
    g = copy.deepcopy(graph)
    for node in g.get("nodes", []):
        if "id" in node:
            node["id"] = str(node["id"])
    for link in g.get("links", []):
        if "source" in link:
            link["source"] = str(link["source"])
        if "target" in link:
            link["target"] = str(link["target"])
    return g


def _to_builtins(x: Any) -> Any:
    """Recursively coerce objects into YAML/JSON-safe Python builtins."""
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    try:
        import numpy as np

        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            return x.tolist()
    except Exception:
        pass
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, dict):
        return {str(_to_builtins(k)): _to_builtins(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, set)):
        return [_to_builtins(v) for v in x]
    if isinstance(x, Enum):
        return x.name
    return str(x)


# =============================================================================
# 2. JSON & YAML Serialization (Paper Fig. 3)
# =============================================================================


def json_to_string(scene_graph_dict: Dict[str, Any], readable_relations: bool = True) -> str:
    """Serialize a slim scene-graph dict (`nodes` + `links`) to formatted JSON."""
    payload = replace_relations(scene_graph_dict) if readable_relations else scene_graph_dict
    return json.dumps(
        payload,
        ensure_ascii=False,
        indent=2,
        default=str,
    )


def scene_graph_to_yaml(graph: Dict[str, Any], *, readable_relations: bool = True) -> str:
    """Serialize a slim scene-graph dict (`nodes` + `links`) to YAML."""
    import yaml

    nodes = [
        {
            "id": str(n.get("id")),
            "base_class": None if n.get("base_class") is None else str(n.get("base_class")),
        }
        for n in graph.get("nodes", [])
    ]
    links = []
    for e in graph.get("links", []):
        labels = e.get("labels", [])
        if readable_relations:
            labels = [readable_relation(str(x)) for x in labels]
        else:
            labels = [str(x) for x in labels]
        links.append(
            {
                "source": str(e.get("source")),
                "target": str(e.get("target")),
                "labels": labels,
            }
        )

    data = _to_builtins({"nodes": nodes, "links": links})
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


# =============================================================================
# 3. Text Serialization (Paper Sec. 3.2, Fig. 3 & V3 Structured Sections)
# =============================================================================


def scene_graph_to_prompt(graph: Dict[str, Any]) -> str:
    """Linearize a scene graph into pipe-separated `s p1, p2 o` statements."""
    relation_map = defaultdict(list)
    for link in graph["links"]:
        src = str(link["source"])
        tgt = str(link["target"])
        labels = link["labels"] if isinstance(link["labels"], list) else [link["labels"]]
        for lbl in labels:
            relation_map[(src, tgt)].append(readable_relation(lbl))

    triples = []
    for (src, tgt), rels in relation_map.items():
        rel_str = ", ".join(sorted(set(rels)))
        triples.append(f"{src} {rel_str} {tgt}")

    return " | ".join(triples)


def scene_graph_to_prompt_short(graph: Dict[str, Any]) -> str:
    """
    Linearize a scene graph into the compact Text format (Paper Sec. 3.2):
      - Membership grouping: `s1, s2 is in o`
      - Predicate merging: `s p1, p2 o`
      - Hierarchical statements emitted first, followed by remaining relations,
        joined by ` | `.
    """
    relation_map = defaultdict(list)
    for link in graph["links"]:
        src = str(link["source"])
        tgt = str(link["target"])
        labels = link["labels"] if isinstance(link["labels"], list) else [link["labels"]]
        for lbl in labels:
            relation_map[(src, tgt)].append(readable_relation(lbl))

    location_groups = defaultdict(list)
    other_triples = []

    for (src, tgt), rels in relation_map.items():
        rel_strs = sorted(set(rels))
        if rel_strs == ["is in"]:
            location_groups[tgt].append(src)
        else:
            rel_str = ", ".join(rel_strs)
            other_triples.append(f"{src} {rel_str} {tgt}")

    grouped_location_triples = [
        f"{', '.join(sorted(entities))} is in {location}"
        for location, entities in location_groups.items()
    ]

    return " | ".join(grouped_location_triples + other_triples)


def _to_token_predicate(readable: str) -> str:
    """Readable -> tokenized (spaces -> underscores); `'is in'` -> `'in'`."""
    r = re.sub(r"\s+", " ", readable.strip()).lower()
    return "in" if r == "is in" else "_".join(r.split())


def _format_v3_structured_sections(
    actors: List[str],
    objects: List[str],
    structural: List[str],
    membership_groups: Dict[str, Set[str]],
    pair_to_preds_readable: Dict[Tuple[str, str], Set[str]],
    mode: str = "nl",
) -> str:
    """Shared formatter for `scene_graph_to_text_v3` and `parse_scenegraph_text_to_structured`."""

    def pair_key(item: Tuple[Tuple[str, str], Set[str]]) -> Tuple[int, str, str]:
        (s, t), _ = item
        return (0 if s == "ego" else 1, s, t)

    relation_lines: List[str] = []

    if mode == "pipe":
        for tgt in sorted(membership_groups.keys()):
            subj = "|".join(sorted(membership_groups[tgt]))
            relation_lines.append(f"({subj}, in, {tgt})")

        for (s, t), preds_readable in sorted(pair_to_preds_readable.items(), key=pair_key):
            preds_token = [_to_token_predicate(p) for p in preds_readable]
            preds_token = sorted(
                set(preds_token), key=lambda p: (PRED_ORDER_TOKEN.get(p, 999), p)
            )
            relation_lines.append(f"({s}, {'|'.join(preds_token)}, {t})")
    else:
        for tgt in sorted(membership_groups.keys()):
            srcs = ", ".join(sorted(membership_groups[tgt]))
            relation_lines.append(f"{srcs} is in {tgt}")

        for (s, t), preds_readable in sorted(pair_to_preds_readable.items(), key=pair_key):
            preds_sorted = sorted(
                set(preds_readable), key=lambda p: (PRED_ORDER_READABLE.get(p, 999), p)
            )
            relation_lines.append(f"{s} {', '.join(preds_sorted)} {t}")

    lines: List[str] = [
        "[Actors]",
        ", ".join(actors) if actors else "NONE",
        "[Objects]",
        ", ".join(objects) if objects else "NONE",
        "[Structural Nodes]",
        ", ".join(structural) if structural else "NONE",
        "[Relations]",
    ]
    lines.extend(relation_lines if relation_lines else ["NONE"])
    return "\n".join(lines)


def scene_graph_to_text_v3(
    graph: Dict[str, Any],
    mode: str = "nl",
) -> str:
    """
    Build a V3 structured scene-graph string with `[Actors]`, `[Objects]`,
    `[Structural Nodes]`, and `[Relations]` sections from a graph dict.
    """
    actors: List[str] = []
    objects: List[str] = []
    structural: List[str] = []

    for n in graph.get("nodes", []):
        nid = str(n.get("id"))
        base = str(n.get("base_class", "")).strip().lower()
        if base in ACTOR_CLASSES_V3:
            actors.append(nid)
        elif base in STRUCTURAL_CLASSES_V3:
            structural.append(nid)
        else:
            objects.append(nid)

    actors = [a for a in actors if a != "ego"]
    if any(str(n.get("id")) == "ego" for n in graph.get("nodes", [])):
        actors = ["ego"] + sorted(actors)
    else:
        actors.sort()
    objects.sort()
    structural.sort()

    readable_graph = replace_relations(graph)
    membership_groups: Dict[str, Set[str]] = defaultdict(set)
    pair_to_preds_readable: Dict[Tuple[str, str], Set[str]] = defaultdict(set)

    for link in readable_graph.get("links", []):
        s = str(link.get("source"))
        t = str(link.get("target"))
        labels = link.get("labels", [])
        if not isinstance(labels, list):
            labels = [labels]
        for lbl in labels:
            if lbl == "is in":
                membership_groups[t].add(s)
            else:
                pair_to_preds_readable[(s, t)].add(lbl)

    return _format_v3_structured_sections(
        actors, objects, structural, membership_groups, pair_to_preds_readable, mode=mode
    )


def parse_scenegraph_text_to_structured(
    text: str,
    mode: str = "nl",
    remove_relations: bool = False,
) -> str:
    """
    Parse a pipe-separated Text scene-graph string into the structured V3 text
    format (`[Actors]`, `[Objects]`, `[Structural Nodes]`, `[Relations]`).
    If `remove_relations=True`, retains entities while clearing all relations
    (used for the `No relations` ablation in Paper Tab. 3a).
    """

    def norm_space(s: str) -> str:
        return re.sub(r"\s+", " ", s.strip())

    def base_of(node_id: str) -> str:
        s = node_id.strip()
        if s.lower() == "ego":
            return "ego"
        if " " in s:
            return s.split(" ", 1)[0].strip().lower()
        if "_" in s:
            return s.split("_", 1)[0].strip().lower()
        return s.lower()

    def split_csv(s: str) -> List[str]:
        return [norm_space(x) for x in s.split(",") if norm_space(x)]

    def norm_pred_readable(p: str) -> str:
        p = norm_space(p).lower()
        aliases = {
            "is in": "is in",
            "in front of": "in direct front of",
        }
        return aliases.get(p, p)

    all_nodes: Set[str] = set()
    membership_groups: Dict[str, Set[str]] = defaultdict(set)
    pair_to_preds_readable: Dict[Tuple[str, str], Set[str]] = defaultdict(set)

    clauses = [norm_space(c) for c in text.split("|") if norm_space(c)]
    node_pat = r"(?:(?:Lane|Road|Junction)\s+\S+|Off\s+Road|\S+)"
    rx_member = re.compile(r"^(?P<sources>.+?)\s+is in\s+(?P<target>.+)$", flags=re.IGNORECASE)
    rx_relation = re.compile(
        rf"^(?P<s>{node_pat})\s+(?P<preds>.+?)\s+(?P<t>{node_pat})$", flags=re.IGNORECASE
    )

    for clause in clauses:
        m = rx_member.match(clause)
        if m:
            srcs = split_csv(m.group("sources"))
            tgt = norm_space(m.group("target"))
            all_nodes.update(srcs)
            all_nodes.add(tgt)
            for s in srcs:
                membership_groups[tgt].add(s)
            continue

        m = rx_relation.match(clause)
        if m:
            s = norm_space(m.group("s"))
            t = norm_space(m.group("t"))
            preds = [norm_pred_readable(x) for x in split_csv(m.group("preds"))]
            all_nodes.update([s, t])
            pair_to_preds_readable[(s, t)].update(preds)

    if remove_relations:
        membership_groups.clear()
        pair_to_preds_readable.clear()

    actors: List[str] = []
    objects: List[str] = []
    structural: List[str] = []

    for nid in all_nodes:
        base = base_of(nid)
        if base in ACTOR_CLASSES_V3:
            actors.append(nid)
        elif base in STRUCTURAL_CLASSES_V3:
            structural.append(nid)
        else:
            objects.append(nid)

    actors = [a for a in actors if a.lower() != "ego"]
    if any(n.lower() == "ego" for n in all_nodes):
        actors = ["ego"] + sorted(actors)
    else:
        actors.sort()
    objects.sort()
    structural.sort()

    return _format_v3_structured_sections(
        actors, objects, structural, membership_groups, pair_to_preds_readable, mode=mode
    )


# =============================================================================
# 4. Free-Form Unstructured Prose Serialization (Paper Sec. 4.5, Tab. 1)
# =============================================================================

_SPATIAL_MAP = {
    "inDFrontOf": ["directly ahead of", "right in front of", "immediately ahead of"],
    "inSFrontOf": ["slightly ahead of", "ahead and to the side of"],
    "atDRearOf": ["directly behind", "right behind", "following behind"],
    "atSRearOf": ["slightly behind", "behind and to the side of"],
    "toLeftOf": ["on the left side of", "to the left of"],
    "toRightOf": ["on the right side of", "to the right of"],
    "isIn": ["located in", "positioned within", "inside of"],
}

_PROX_MAP = {
    "near": ["near", "close to"],
    "visible": ["visible to", "in view of"],
    "near_coll": ["in near collision with", "dangerously close to colliding with"],
    "super_near": ["super near to", "extremely close to"],
    "very_near": ["very near to", "very close to"],
    "safety_hazard": ["posing a safety hazard to", "creating a hazard for"],
}

_TOPOLOGY_MAP = {
    "travelsTo": ["traveling towards", "heading to"],
    "laneChange": ["performing a lane change near", "changing lanes relative to"],
    "opposes": ["in the opposing lane to", "moving opposite to"],
}

_REGULATION_MAP = {
    "controlsTrafficOf": ["controlling the traffic of", "regulating the flow for"],
}

_TEMPLATES = [
    "{actor} is {clause}",
    "{actor} appears {clause}",
    "{actor} can be seen {clause}",
]

_AND_WORDS = [
    "and",
    "as well as",
    "along with",
]

_INTROS = [
    "The ego vehicle is driving in the scene.",
    "The scene shows the ego vehicle in motion.",
    "The ego vehicle is navigating through the environment.",
]

_LATERAL_KEYS = {"toLeftOf", "toRightOf"}


def _pick(options: List[str], rng: random.Random, use_random: bool = True) -> str:
    if not options:
        return ""
    return rng.choice(options) if use_random else options[0]


def _get_entity_name(
    node_type: str, seen_types: Dict[str, int], rng: random.Random, use_random: bool = True
) -> str:
    if node_type == "ego":
        return "the ego vehicle"

    first = [f"a {node_type}", f"one {node_type}"]
    repeat = [f"another {node_type}", f"a different {node_type}", f"a second {node_type}"]

    if seen_types[node_type] == 0:
        seen_types[node_type] += 1
        return _pick(first, rng, use_random)
    seen_types[node_type] += 1
    return _pick(repeat, rng, use_random)


def _build_clause(
    actor: str,
    target: str,
    spatial: str,
    lateral: str,
    prox: str,
    topology: str,
    regulation: str,
    rng: random.Random,
    use_random: bool = True,
) -> str:
    clauses = [c for c in [spatial, lateral, prox, topology, regulation] if c]
    if use_random:
        rng.shuffle(clauses)
    if not clauses:
        return ""

    clauses[-1] = f"{clauses[-1]} {target}"

    if len(clauses) == 1:
        clause = clauses[0]
    else:
        clause = ", ".join(clauses[:-1]) + f" {_pick(_AND_WORDS, rng, use_random)} " + clauses[-1]

    template = _pick(_TEMPLATES, rng, use_random)
    return template.format(actor=actor, clause=clause)


def scene_graph_to_unstructured_text(
    graph_dict: Dict[str, Any], use_random: bool = True
) -> str:
    """
    Generate an image-caption-style unstructured prose description of the scene
    graph (`Free-form` serialization baseline in Paper Sec. 4.5, Tab. 1).
    Uses a local RNG seeded deterministically from the graph content so global
    `random` state is never mutated.
    """
    rng = random.Random(str(graph_dict) if use_random else 0)

    nodes = graph_dict.get("nodes", [])
    links = graph_dict.get("links", [])

    seen_types: Dict[str, int] = defaultdict(int)
    id_to_name: Dict[Any, str] = {}

    for n in sorted(nodes, key=lambda x: str(x["id"])):
        node_type = n.get("base_class", "unknown")
        id_to_name[n["id"]] = _get_entity_name(node_type, seen_types, rng, use_random)

    actor_clauses = []

    for link in links:
        subj = link["source"]
        obj = link["target"]
        labels = link.get("labels", [])

        subj_name = id_to_name.get(subj, f"actor_{subj}")
        obj_name = id_to_name.get(obj, f"actor_{obj}")

        rels = {"spatial": "", "lateral": "", "prox": "", "topology": "", "regulation": ""}

        for rel in labels:
            if rel in _SPATIAL_MAP:
                phrase = _pick(_SPATIAL_MAP[rel], rng, use_random)
                if rel in _LATERAL_KEYS:
                    rels["lateral"] = phrase
                else:
                    rels["spatial"] = phrase
            elif rel in _PROX_MAP:
                rels["prox"] = _pick(_PROX_MAP[rel], rng, use_random)
            elif rel in _TOPOLOGY_MAP:
                rels["topology"] = _pick(_TOPOLOGY_MAP[rel], rng, use_random)
            elif rel in _REGULATION_MAP:
                rels["regulation"] = _pick(_REGULATION_MAP[rel], rng, use_random)

        if not any(rels.values()):
            continue

        clause = _build_clause(
            subj_name,
            obj_name,
            rels["spatial"],
            rels["lateral"],
            rels["prox"],
            rels["topology"],
            rels["regulation"],
            rng,
            use_random,
        )
        if clause:
            actor_clauses.append(clause)

    text = _pick(_INTROS, rng, use_random) + " "
    if not actor_clauses:
        return text.strip()

    sentences = [clause.capitalize() + "." for clause in actor_clauses]
    text += " ".join(sentences)
    return text.strip()
