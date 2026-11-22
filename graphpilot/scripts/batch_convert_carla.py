"""
Offline batch conversion of pickled CARLA scene graphs (`*.pkl`) into serialized
`.txt` (Text), `.json` (JSON), and `.yaml` (YAML) files across all three
abstraction levels (`Full`, `Road-Level`, and `Actor-Only`).
"""

from __future__ import annotations

import argparse
import os
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import List, Tuple

from networkx.readwrite import json_graph
from tqdm import tqdm

from graphpilot.abstraction import (
    abstract_structural_object_nodes,
    collapse_lanes_to_roads,
    slim_graph,
)
from graphpilot.carla_sgg.sgg_abstractor import process_to_junction_rsv2
from graphpilot.io import load_scene_graph
from graphpilot.serialization import (
    json_to_string,
    scene_graph_to_prompt_short,
    scene_graph_to_yaml,
)


def gather_tasks(
    dataset_root: Path,
    index_file: Path,
    skip_existing: bool = False,
) -> List[Tuple[Path, Path, str]]:
    """
    Collect every `*.pkl` inside each route's `scene_graph` folder listed in `index_file`.
    Returns a list of `(pkl_path, sg_root, frame_id)` tuples.
    """
    tasks: List[Tuple[Path, Path, str]] = []

    with index_file.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            route_rel = line.split()[0]
            sg_root = dataset_root / route_rel / "scene_graph"

            if not sg_root.is_dir():
                print(f"[miss] {sg_root} not found")
                continue

            for pkl_path in sorted(sg_root.glob("*.pkl")):
                if not pkl_path.is_file():
                    continue
                frame_id = pkl_path.stem
                want = [
                    sg_root / f"{frame_id}.json",
                    sg_root / f"{frame_id}_road_level.json",
                    sg_root / f"{frame_id}_actor_only.json",
                    sg_root / f"{frame_id}.yaml",
                    sg_root / f"{frame_id}_road_level.yaml",
                    sg_root / f"{frame_id}_actor_only.yaml",
                    sg_root / f"{frame_id}.txt",
                    sg_root / f"{frame_id}_road_level.txt",
                    sg_root / f"{frame_id}_actor_only.txt",
                ]
                if skip_existing and all(p.exists() for p in want):
                    continue
                tasks.append((pkl_path, sg_root, frame_id))

    return tasks


def _worker(task: Tuple[Path, Path, str]) -> bool:
    """Convert one frame into Full, Road-Level, and Actor-Only Text/JSON/YAML files."""
    pkl_path, sg_root, frame_id = task
    try:
        sg_nx = load_scene_graph(sg_path=pkl_path)

        sg_rsv = process_to_junction_rsv2(sg_nx)
        sg_rsv_road_level, _ = collapse_lanes_to_roads(sg_rsv)
        sg_rsv_actor_only = abstract_structural_object_nodes(sg_rsv)

        sg_json = json_graph.node_link_data(sg_rsv)
        sg_json_road_level = json_graph.node_link_data(sg_rsv_road_level)
        sg_json_actor_only = json_graph.node_link_data(sg_rsv_actor_only)

        slim_dict = slim_graph(sg_json, drop_lane_lane_rels=True)
        slim_dict_road_level = slim_graph(sg_json_road_level, drop_lane_lane_rels=True)
        slim_dict_actor_only = slim_graph(sg_json_actor_only, drop_lane_lane_rels=True)

        text_prompt = scene_graph_to_prompt_short(slim_dict)
        text_prompt_road_level = scene_graph_to_prompt_short(slim_dict_road_level)
        text_prompt_actor_only = scene_graph_to_prompt_short(slim_dict_actor_only)

        yaml_text = scene_graph_to_yaml(slim_dict)
        yaml_text_road_level = scene_graph_to_yaml(slim_dict_road_level)
        yaml_text_actor_only = scene_graph_to_yaml(slim_dict_actor_only)

        (sg_root / f"{frame_id}.json").write_text(
            json_to_string(slim_dict), encoding="utf-8"
        )
        (sg_root / f"{frame_id}_road_level.json").write_text(
            json_to_string(slim_dict_road_level), encoding="utf-8"
        )
        (sg_root / f"{frame_id}_actor_only.json").write_text(
            json_to_string(slim_dict_actor_only), encoding="utf-8"
        )

        (sg_root / f"{frame_id}.yaml").write_text(yaml_text, encoding="utf-8")
        (sg_root / f"{frame_id}_road_level.yaml").write_text(
            yaml_text_road_level, encoding="utf-8"
        )
        (sg_root / f"{frame_id}_actor_only.yaml").write_text(
            yaml_text_actor_only, encoding="utf-8"
        )

        (sg_root / f"{frame_id}.txt").write_text(text_prompt, encoding="utf-8")
        (sg_root / f"{frame_id}_road_level.txt").write_text(
            text_prompt_road_level, encoding="utf-8"
        )
        (sg_root / f"{frame_id}_actor_only.txt").write_text(
            text_prompt_actor_only, encoding="utf-8"
        )

        return True
    except Exception as exc:  # pylint: disable=broad-except
        print(f"  {pkl_path}: {exc}")
        return False


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset_root",
        type=Path,
        help="Dataset root that contains all route folders",
    )
    parser.add_argument(
        "--index",
        default="dataset_index.txt",
        help="Index file relative to dataset root [default: dataset_index.txt]",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, cpu_count()),
        help="Number of worker processes (default: min(8, nCPU))",
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip frames whose converted scene-graph files already exist",
    )
    args = parser.parse_args()

    root = args.dataset_root.expanduser().resolve()
    index = (root / args.index).resolve()

    if not index.is_file():
        parser.error(f"index file {index} not found")

    tasks = gather_tasks(root, index, args.skip_existing)
    if not tasks:
        print("Nothing to convert - all scene-graphs already processed?")
        return

    n_routes = len({t[1].parent for t in tasks})
    print(f"  Found {len(tasks)} graphs in {n_routes} routes.")
    print(f"  Spawning {args.workers} worker processes ...")

    with Pool(args.workers) as pool:
        for _ in tqdm(
            pool.imap_unordered(_worker, tasks),
            total=len(tasks),
            unit="graph",
            desc="Converting",
        ):
            pass

    print("  Conversion finished.")


if __name__ == "__main__":
    main()
