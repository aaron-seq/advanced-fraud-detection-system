"""
Payment Validation Package

Scores a payment's source and names the extra check it needs:
- Device binding
- Location
- Amount, velocity and cross-border rules
"""

from .source_validator import PaymentSourceValidator

__all__ = ["PaymentSourceValidator"]
