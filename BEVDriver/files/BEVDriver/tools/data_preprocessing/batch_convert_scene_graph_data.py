#!/usr/bin/env python3
"""
[GraphPilot] Convert pickled CARLA scene graphs (`*.pkl`) into Full, Road-Level,
and Actor-Only `.txt`, `.json`, and `.yaml` files for all routes in `dataset_index.txt`.
"""

from graphpilot.scripts.batch_convert_carla import main

if __name__ == "__main__":
    main()
