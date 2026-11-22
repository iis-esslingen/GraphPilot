#!/usr/bin/env python3
"""
[GraphPilot] Wrapper for `graphpilot-convert` (`graphpilot.scripts.batch_convert_carla`).

Converts `scene_graph/*.pkl` files across SimLingo route folders into
`Full`, `Road-Level` (`_road_level`), and `Actor-Only` (`_actor_only`)
`.txt` (Text), `.json` (JSON), and `.yaml` (YAML) representations.

Example:
    python tools/batch_convert_scene_graph_data.py \
        --root database/simlingo_dataset --deep --workers 16
"""

from graphpilot.scripts.batch_convert_carla import main

if __name__ == "__main__":
    main()
