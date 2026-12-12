#!/usr/bin/env python3
"""
Minimal GS assembly for the collusion-ring two-step pipeline.

Full project version may include Sinkhorn scaling and simulators; this subset only
implements ``assemble_gs`` as required by ``two_step_shares_collusion_ring``.
"""

from __future__ import annotations

import numpy as np


def assemble_gs(SA: np.ndarray, SP: np.ndarray, SR: np.ndarray) -> np.ndarray:
    """
    Assemble dense GS with block structure and symmetry.

    Node order: [M | A | P | R]; shapes:
      SA: (M x A), SP: (M x P), SR: (M x R)
    """
    M, A = SA.shape
    _, P = SP.shape
    _, R = SR.shape

    zero_MM = np.zeros((M, M), float)
    zero_AA = np.zeros((A, A), float)
    zero_PP = np.zeros((P, P), float)
    zero_RR = np.zeros((R, R), float)
    zero_AP = np.zeros((A, P), float)
    zero_AR = np.zeros((A, R), float)
    zero_PR = np.zeros((P, R), float)

    top = np.hstack([zero_MM, SA, SP, SR])
    midA = np.hstack([SA.T, zero_AA, zero_AP, zero_AR])
    midP = np.hstack([SP.T, zero_AP.T, zero_PP, zero_PR])
    midR = np.hstack([SR.T, zero_AR.T, zero_PR.T, zero_RR])
    GS = np.vstack([top, midA, midP, midR])
    return GS
