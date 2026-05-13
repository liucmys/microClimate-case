#!/usr/bin/env python3
"""Shared meteorological helper functions for scripts."""

from __future__ import annotations

import numpy as np


def rh_from_q_t_p(q: float | np.ndarray, t_k: np.ndarray, p_pa: float) -> np.ndarray:
    """Compute RH ratio from specific humidity, temperature (K), and pressure (Pa)."""
    e = q * p_pa / (0.622 + 0.378 * q)
    t_c = t_k - 273.15
    es = 610.94 * np.exp((17.625 * t_c) / (t_c + 243.04))
    return np.clip(e / es, 0.0, 1.2)
