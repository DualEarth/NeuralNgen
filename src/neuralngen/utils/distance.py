# src/neuralngen/utils/distance.py

import numpy as np
import torch


def haversine_distance(lat1, lon1, lat2, lon2, radius_km=6371.0):
    """
    Compute great-circle distance (Haversine formula) between two points in degrees.

    Parameters
    ----------
    lat1, lon1 : float
        Latitude and longitude of point 1 (in degrees)
    lat2, lon2 : float
        Latitude and longitude of point 2 (in degrees)
    radius_km : float
        Radius of the Earth in kilometers.

    Returns
    -------
    float
        Distance in kilometers
    """
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad

    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    )
    c = 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

    return radius_km * c


def compute_distance_matrix(x_info, normalize=False):
    """
    Compute pairwise distance matrix between all sites in x_info.

    Parameters
    ----------
    x_info_list : list of dict
        Each dict contains:
        - "gauge_id"
        - "gauge_lat"
        - "gauge_lon"
    normalize : bool
        If True, returns matrix scaled between 0 and 1.

    Returns
    -------
    torch.Tensor
        Distance matrix of shape (n_sites, n_sites), dtype=float32
    """
    # Convert lat/lon to numpy arrays
    lats = np.array([site["gauge_lat"] for site in x_info])
    lons = np.array([site["gauge_lon"] for site in x_info])

    if (
        not np.isfinite([lats, lons]).all()
        or (np.abs(lats) > 90).any()
        or (np.abs(lons) > 180).any()
    ):
        raise ValueError("Invalid gauge coordinates")
    dist_mat = haversine_distance(lats[:, None], lons[:, None], lats, lons)
    if normalize:
        max_val = dist_mat.max()
        if max_val > 0:
            dist_mat = dist_mat / max_val

    return torch.tensor(dist_mat, dtype=torch.float32)
