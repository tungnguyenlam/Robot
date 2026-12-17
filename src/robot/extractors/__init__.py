"""3D hand and object pose extractors (Month 2 baselines)."""

from robot.extractors.base import (
    EXTRACTORS,
    GroundTruthExtractor,
    PoseExtractor,
    register_extractor,
)
from robot.extractors.stablehand import StableHandExtractor, WiLoRStableHandExtractor
from robot.extractors.wilor import WiLoRExtractor

__all__ = [
    "EXTRACTORS",
    "GroundTruthExtractor",
    "PoseExtractor",
    "StableHandExtractor",
    "WiLoRExtractor",
    "WiLoRStableHandExtractor",
    "register_extractor",
]
