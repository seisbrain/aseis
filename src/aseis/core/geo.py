"""Small geographic helpers shared by the Python layers."""

from __future__ import annotations

import numpy as np

#: Radius (km) of the sphere of :func:`distance_km` and :func:`ecef_km`.
EARTH_RADIUS_KM = 6371.0


def wrap_longitude(lon):
    """
    Longitudes wrapped into [-180, 180) degrees (a float for a scalar, an
    array otherwise); values already in range are returned unchanged (bit
    for bit), NaN stays NaN.
    """
    lon = np.asarray(lon, dtype=np.float64)
    inside = (lon >= -180.0) & (lon < 180.0)
    wrapped = np.mod(lon + 180.0, 360.0)
    # A value a rounding error below -180 (mod 360) gives exactly 360.
    wrapped = np.where(wrapped >= 360.0, 0.0, wrapped) - 180.0
    out = np.where(inside | np.isnan(lon), lon, wrapped)
    return float(out) if out.ndim == 0 else out


def distance_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """
    Great-circle distances (km) on the 6371 km sphere between points in
    degrees (arrays broadcast; haversine formula).
    """
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp, dl = p2 - p1, np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def ecef_km(lat, lon, depth_km) -> np.ndarray:
    """
    Cartesian coordinates (km, shape ``(n, 3)``) of points at a latitude,
    longitude (degrees) and depth (km below the 6371 km sphere).
    """
    p, lam = np.radians(lat), np.radians(lon)
    r = EARTH_RADIUS_KM - np.asarray(depth_km, dtype=np.float64)
    return np.column_stack(
        [r * np.cos(p) * np.cos(lam), r * np.cos(p) * np.sin(lam), r * np.sin(p)]
    )


__all__ = ["EARTH_RADIUS_KM", "distance_km", "ecef_km", "wrap_longitude"]
