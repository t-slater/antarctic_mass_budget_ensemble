"""Polar-stereographic transforms referenced to 71 S (WGS84)."""
from __future__ import annotations

import numpy as np


def ll2ps(lat, lon):
    phi_c = -71
    a = 6378137.0
    e = 0.08181919
    lambda_0 = 0
    lat = np.radians(lat)
    phi_c = np.radians(phi_c)
    lon = np.radians(lon)
    t = np.tan(np.pi / 4 + lat / 2) / (
        (1 - e * np.sin(-lat)) / (1 + e * np.sin(-lat))
    ) ** (e / 2)
    t_c = np.tan(np.pi / 4 + phi_c / 2) / (
        (1 - e * np.sin(-phi_c)) / (1 + e * np.sin(-phi_c))
    ) ** (e / 2)
    m_c = np.cos(-phi_c) / np.sqrt(1 - e**2 * (np.sin(-phi_c)) ** 2)
    rho = a * m_c * t / t_c
    x = -rho * np.sin(-lon + lambda_0)
    y = rho * np.cos(-lon + lambda_0)
    return x, y


def ps2ll(x, y):
    phi_c = -71
    a = 6378137.0
    e = 0.08181919
    lambda_0 = 0
    phi_c = -phi_c * (np.pi / 180)
    lambda_0 = -lambda_0 * (np.pi / 180)
    x = -x
    y = -y
    t_c = np.tan(np.pi / 4 - phi_c / 2) / (
        (1 - e * np.sin(phi_c)) / (1 + e * np.sin(phi_c))
    ) ** (e / 2)
    m_c = np.cos(phi_c) / np.sqrt(1 - e**2 * (np.sin(phi_c)) ** 2)
    rho = np.sqrt(x**2 + y**2)
    t = rho * t_c / (a * m_c)
    chi = np.pi / 2 - 2 * np.arctan(t)
    lat = (
        chi
        + (e**2 / 2 + 5 * e**4 / 24 + e**6 / 12 + 13 * e**8 / 360) * np.sin(2 * chi)
        + (7 * e**4 / 48 + 29 * e**6 / 240 + 811 * e**8 / 11520) * np.sin(4 * chi)
        + (7 * e**6 / 120 + 81 * e**8 / 1120) * np.sin(6 * chi)
        + (4279 * e**8 / 161280) * np.sin(8 * chi)
    )
    lon = lambda_0 + np.arctan2(x, -y)
    lat = -lat
    lon = -lon
    lon = np.mod(lon + np.pi, 2 * np.pi) - np.pi
    return lat * (180 / np.pi), lon * (180 / np.pi)
