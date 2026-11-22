"""
Prompt injection templates (Paper Sec. 3.3, Fig. 4) and dataset frame loader.

Supported `scene_text_version` identifiers:
  - Template V1: `"v1"` (Text), `"v1_json"`, `"v1_yaml"`, `"v1_freeform"`
  - Template V2: `"v2"` (Text), `"v2_json"`, `"v2_yaml"`, `"v2_freeform"`
  - Template V3: `"v3"` (Text), `"v3_json"`, `"v3_yaml"`, `"v3_freeform"`,
                 `"v3_empty"`, `"v3_no-relations"`
"""

from pathlib import Path
from typing import Union

from .serialization import parse_scenegraph_text_to_structured

SUPPORTED_SCENE_TEXT_VERSIONS = (
    "v1",
    "v1_json",
    "v1_yaml",
    "v1_freeform",
    "v2",
    "v2_json",
    "v2_yaml",
    "v2_freeform",
    "v3",
    "v3_json",
    "v3_yaml",
    "v3_freeform",
    "v3_empty",
    "v3_no-relations",
)


def get_scene_graph_ext(scene_text_version: str) -> str:
    """Return file extension (`'txt'`, `'json'`, or `'yaml'`) for `scene_text_version`."""
    if "json" in scene_text_version:
        return "json"
    if "yaml" in scene_text_version:
        return "yaml"
    return "txt"


def get_scene_graph_path(
    route_path: Union[str, Path],
    frame_id: int,
    ext: str,
    road_level: bool = False,
    actor_only: bool = False,
) -> Path:
    """Resolve the precomputed scene-graph file path for a given route and frame."""
    sg_dir = Path(route_path) / "scene_graph"
    fid = int(frame_id)

    if road_level:
        suffix = "_road_level"
    elif actor_only:
        suffix = "_actor_only"
    else:
        suffix = ""

    return sg_dir / f"{fid:04d}{suffix}.{ext}"


def format_scene_graph_prompt(
    instruction_text: str,
    scene_graph_str: str = "",
    scene_text_version: str = "v3",
    already_structured_v3_text: bool = False,
) -> str:
    """
    Combine a natural-language `instruction_text` and serialized `scene_graph_str`
    using prompt template V1, V2, or V3 (Paper Sec. 3.3, Fig. 4).

    When `scene_text_version` is `"v3"` or `"v3_no-relations"` and
    `already_structured_v3_text` is `False`, a pipe-separated `Text` serialization
    is automatically converted into the sectioned V3 text representation.
    """
    v = scene_text_version

    # --- Template V1 ---
    if v in {"v1", "v1_json", "v1_yaml", "v1_freeform"}:
        sg_body = scene_graph_str.strip() if v != "v1" else scene_graph_str
        return f"{instruction_text} Current Scene-Graph where you are the ego vehicle: {sg_body}"

    # --- Template V2 ---
    if v in {"v2", "v2_json", "v2_yaml", "v2_freeform"}:
        sg_body = scene_graph_str.strip() if v != "v2" else scene_graph_str
        return (
            "You are the ego vehicle.\n\n"
            f"## Scene-Graph:\n{sg_body}\n\n"
            f"## Navigation Command:\n{instruction_text}"
        )

    # --- Template V3 ---
    if v == "v3_empty":
        return (
            "You are the ego vehicle.\n\n"
            "## SCENE-GRAPH (read-only)\n"
            "```text\n"
            "```\n\n"
            "## PRIMARY OBJECTIVE\n"
            "Follow the Navigation Command exactly.\n\n"
            "## NAVIGATION COMMAND\n"
            f"{instruction_text}"
        )

    if v in {"v3", "v3_no-relations"}:
        if already_structured_v3_text and v == "v3":
            sg_body = scene_graph_str
        else:
            sg_body = parse_scenegraph_text_to_structured(
                text=scene_graph_str, remove_relations=(v == "v3_no-relations")
            )
        fence = "text"
    elif v == "v3_json":
        sg_body = scene_graph_str
        fence = "json"
    elif v == "v3_yaml":
        sg_body = scene_graph_str
        fence = "yaml"
    elif v == "v3_freeform":
        sg_body = scene_graph_str
        fence = "text"
    else:
        return instruction_text

    return (
        "You are the ego vehicle.\n\n"
        "## SCENE-GRAPH (read-only)\n"
        f"```{fence}\n"
        f"{sg_body.strip()}\n"
        "```\n\n"
        "## PRIMARY OBJECTIVE\n"
        "Follow the Navigation Command exactly.\n\n"
        "## NAVIGATION COMMAND\n"
        f"{instruction_text}"
    )


def load_and_format_scene_graph_prompt(
    route_path: Union[str, Path],
    frame_id: int,
    instruction_text: str,
    scene_text_version: str = "v3",
    road_level: bool = False,
    actor_only: bool = False,
) -> str:
    """
    Load a precomputed scene-graph file (`*.txt`, `*.json`, or `*.yaml`) for
    `(route_path, frame_id)` and inject it into `instruction_text` using
    `scene_text_version`.
    """
    v = scene_text_version

    if v == "v3_empty":
        return format_scene_graph_prompt(
            instruction_text=instruction_text,
            scene_graph_str="",
            scene_text_version=v,
        )

    if v in {"v1", "v2", "v3", "v3_no-relations"}:
        ext = "txt"
    elif v in {"v1_json", "v2_json", "v3_json"}:
        ext = "json"
    elif v in {"v1_yaml", "v2_yaml", "v3_yaml"}:
        ext = "yaml"
    else:
        return instruction_text

    sg_path = get_scene_graph_path(
        route_path=route_path,
        frame_id=frame_id,
        ext=ext,
        road_level=road_level,
        actor_only=actor_only,
    )
    try:
        raw_text = sg_path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Missing precomputed scene-graph file {sg_path} for frame {frame_id}"
        ) from exc

    return format_scene_graph_prompt(
        instruction_text=instruction_text,
        scene_graph_str=raw_text if ext == "txt" else raw_text.strip(),
        scene_text_version=v,
    )


def format_simlingo_driving_prompt(
    sg_path_raw: Union[str, bytes, Path, None],
    speed_rounded: float,
    nav_command: str,
    scene_text_version: str = "v2_json",
) -> str:
    """
    Build SimLingo's speed + navigation driving prompt conditioned on a
    precomputed scene-graph file (`V1`, `V2`, or `V3` across `Text`/`JSON`/`YAML`).
    """
    v = scene_text_version

    if v == "v3_empty":
        return (
            "You are the ego vehicle.\n\n"
            "## CURRENT SCENE-GRAPH (read-only)\n"
            "```text\n"
            "```\n\n"
            f"## CURRENT SPEED\n{speed_rounded} m/s.\n\n"
            "## PRIMARY OBJECTIVE\n"
            "Follow the Navigation Command exactly.\n\n"
            "## NAVIGATION COMMAND\n"
            f"{nav_command} Predict the waypoints."
        )

    if hasattr(sg_path_raw, "decode"):
        sg_path_str = sg_path_raw.decode("utf-8")
    else:
        sg_path_str = str(sg_path_raw) if sg_path_raw is not None else ""

    scene_graph_path = Path(sg_path_str) if sg_path_str else None

    if scene_graph_path is None or not scene_graph_path.exists():
        sg_str = "NONE"
        prefix = "json" if "json" in v else ("yaml" if "yaml" in v else "text")
    else:
        sg_str = scene_graph_path.read_text(encoding="utf-8")
        if "json" in v:
            sg_str = sg_str.strip()
            prefix = "json"
        elif "yaml" in v:
            sg_str = sg_str.strip()
            prefix = "yaml"
        else:
            if v in {"v3", "v3_no-relations"}:
                sg_str = parse_scenegraph_text_to_structured(
                    sg_str, remove_relations=(v == "v3_no-relations")
                )
            prefix = "text"

    if v in {"v1", "v1_json", "v1_yaml"}:
        return (
            f"Current speed: {speed_rounded} m/s. {nav_command} "
            f"Current Scene-Graph where you are the ego vehicle: {sg_str} "
            "Predict the waypoints."
        )

    if v in {"v2", "v2_json", "v2_yaml"}:
        return (
            "You are the ego vehicle.\n\n"
            f"## Current scene-graph:\n{sg_str}\n\n"
            f"## Current speed:\n{speed_rounded} m/s.\n\n"
            f"## Navigation command:\n{nav_command} Predict the waypoints."
        )

    if v in {"v3", "v3_no-relations", "v3_json", "v3_yaml"}:
        return (
            "You are the ego vehicle.\n\n"
            "## CURRENT SCENE-GRAPH (read-only)\n"
            f"```{prefix}\n"
            f"{sg_str.strip()}\n"
            "```\n\n"
            f"## CURRENT SPEED\n{speed_rounded} m/s.\n\n"
            "## PRIMARY OBJECTIVE\n"
            "Follow the Navigation Command exactly.\n\n"
            "## NAVIGATION COMMAND\n"
            f"{nav_command} Predict the waypoints."
        )

    raise ValueError(f"Unsupported scene_text_version: {v!r}")
