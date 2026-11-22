"""
Scene-graph vocabularies, class groupings, predicate ordering, and noise presets.
"""

from typing import Dict, Set, Tuple

RELATION_READABLE: Dict[str, str] = {
    # spatial / directional / lateral placement
    "isIn": "is in",
    "inDFrontOf": "in direct front of",
    "inSFrontOf": "in side front of",
    "atDRearOf": "at direct rear of",
    "atSRearOf": "at side rear of",
    "toLeftOf": "left of",
    "toRightOf": "right of",
    # proximity / risk
    "near_coll": "near collision to",
    "super_near": "super near to",
    "very_near": "very near to",
    "near": "near to",
    "visible": "visible to",
    "safety_hazard": "safety hazard to",
    # lane-graph topology
    "travelsTo": "travels to",
    "laneChange": "lane change",
    "opposes": "opposes",
    # regulation
    "controlsTrafficOf": "controls traffic of",
}

ACTOR_CLASSES: Set[str] = {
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
    "vehicle",
    "trailer",
    "rider",
}

# Backwards-compatible alias
ACTOR_CLASSES_V3: Set[str] = ACTOR_CLASSES

STRUCTURAL_CLASSES: Set[str] = {
    "lane",
    "road",
    "junction",
    "off road",
    "off_road",
    "crosswalk",
}

STRUCTURAL_CLASSES_V3: Set[str] = STRUCTURAL_CLASSES

PRED_ORDER_READABLE: Dict[str, int] = {
    "in direct front of": 10,
    "in side front of": 11,
    "at direct rear of": 12,
    "at side rear of": 13,
    "left of": 20,
    "right of": 21,
    "near collision to": 29,
    "super near to": 30,
    "very near to": 31,
    "near to": 32,
    "visible to": 40,
    "safety hazard to": 41,
    "travels to": 50,
    "lane change": 51,
    "opposes": 52,
    "controls traffic of": 60,
}

PRED_ORDER_TOKEN: Dict[str, int] = {
    "in": 0,
    "in_direct_front_of": 10,
    "in_side_front_of": 11,
    "at_direct_rear_of": 12,
    "at_side_rear_of": 13,
    "left_of": 20,
    "right_of": 21,
    "near_collision_to": 29,
    "super_near_to": 30,
    "very_near_to": 31,
    "near_to": 32,
    "visible_to": 40,
    "safety_hazard_to": 41,
    "travels_to": 50,
    "lane_change": 51,
    "opposes": 52,
    "controls_traffic_of": 60,
}

# Paper Sec. 8.3: node/edge dropout (20%-60%) and semantic label corruption (10%-30%)
NOISE_PRESETS: Dict[str, Tuple[float, float]] = {
    "none": (0.0, 0.0),
    "soft": (0.2, 0.1),
    "medium": (0.4, 0.2),
    "heavy": (0.6, 0.3),
}
