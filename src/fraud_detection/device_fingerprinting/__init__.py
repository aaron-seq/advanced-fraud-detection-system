"""
Device Fingerprinting Package

Builds a device fingerprint from request headers, network context and, when
supplied, browser and behavioural attributes, then scores its risk.
"""

from .attribute_collector import (
    BehavioralAttributeCollector,
    DeviceAttributeCollector,
    NetworkContextCollector,
)
from .collision_detector import CollisionDetector
from .fingerprint_generator import StableFingerprintGenerator
from .risk_evaluator import DeviceRiskEvaluator
from .visitor_fingerprint import VisitorFingerprintEngine

__all__ = [
    "BehavioralAttributeCollector",
    "CollisionDetector",
    "DeviceAttributeCollector",
    "DeviceRiskEvaluator",
    "NetworkContextCollector",
    "StableFingerprintGenerator",
    "VisitorFingerprintEngine",
]
