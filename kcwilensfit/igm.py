"""Intergalactic-medium transmission for rest-UV template fits (Madau 1995).

Approximation: the first four Lyman-series lines and the Lyman continuum, mean-sightline
transmission.  Real sightlines scatter strongly about this mean (especially at z > 3.5), so use it to
stop a fit being driven by the blue side of Lya, not as a measurement of the IGM.
"""
from __future__ import annotations

import numpy as np

# Madau (1995) Lyman-series wavelengths [A] and coefficients A_j (Lya, Lyb, Lyg, Lyd)
_LY_LAM = np.array([1215.67, 1025.72, 972.537, 949.743])
_LY_A = np.array([3.6e-3, 1.7e-3, 1.2e-3, 9.3e-4])


def tau_eff(wave_obs, z: float) -> np.ndarray:
    """Effective optical depth at observed wavelengths ``wave_obs`` [A] for a source at z."""
    w = np.atleast_1d(np.asarray(wave_obs, float))
    tau = np.zeros_like(w)
    for lam_j, a in zip(_LY_LAM, _LY_A):
        m = w < lam_j * (1.0 + z)
        tau[m] += a * (w[m] / lam_j) ** 3.46
    xc, xe = w / 911.76, 1.0 + z
    m = w < 911.76 * (1.0 + z)
    t = (0.25 * xc[m] ** 3 * (xe ** 0.46 - xc[m] ** 0.46)
         + 9.4 * xc[m] ** 1.5 * (xe ** 0.18 - xc[m] ** 0.18)
         - 0.7 * xc[m] ** 3 * (xc[m] ** -1.32 - xe ** -1.32)
         - 0.023 * (xe ** 1.68 - xc[m] ** 1.68))
    tau[m] += np.clip(t, 0.0, None)
    return tau


def transmission(wave_obs, z: float) -> np.ndarray:
    """exp(-tau_eff): multiply a rest-frame model, redshifted to ``wave_obs``, by this."""
    return np.exp(-tau_eff(wave_obs, z))


def transmission_rest(wave_rest, z: float) -> np.ndarray:
    """Same as :func:`transmission` for REST wavelengths (observed = rest * (1+z))."""
    return transmission(np.asarray(wave_rest, float) * (1.0 + z), z)
