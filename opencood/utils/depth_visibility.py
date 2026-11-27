"""Training-time visibility of peer LiDAR returns behind annotated vehicles."""

from typing import Mapping, NamedTuple, Sequence, Tuple

import numpy as np

from opencood.utils.transformation_utils import x_to_world


class VehicleBox(NamedTuple):
    center: np.ndarray
    axes: np.ndarray
    half_size: np.ndarray
    radius: float


def vehicle_occluders(vehicles: Mapping) -> Tuple[VehicleBox, ...]:
    """Convert OPV2V actors with vehicle-local centers and half extents to world boxes."""
    boxes = []
    for actor in vehicles.values():
        pose = list(actor["location"]) + list(actor["angle"])
        transform = x_to_world(pose)
        axes = transform[:3, :3]
        center = transform[:3, 3] + axes @ np.asarray(actor["center"], dtype=np.float64)
        half_size = np.asarray(actor["extent"], dtype=np.float64)
        if not (np.isfinite(center).all() and np.isfinite(half_size).all()
                and (half_size > 0).all()):
            raise ValueError("Vehicle box requires a finite pose and positive half extents")
        boxes.append(VehicleBox(center, axes, half_size, float(np.linalg.norm(half_size))))
    return tuple(boxes)


def occluded_by_vehicles(
    camera_origin_world: np.ndarray,
    candidate_xyz_world: np.ndarray,
    boxes: Sequence[VehicleBox],
    surface_margin_m: float = 0.3,
    min_chord_m: float = 0.5,
    edge_margin_m: float = 0.1,
) -> np.ndarray:
    """Test peer points on visible camera rays. Distances are metres along each ray.

    A ray must cross a chord of the inset box interior. Its measured point must
    also lie past the *original* box exit plus the surface margin. A vehicle
    containing the camera cannot serve as an occluder for that camera.
    """
    margins = np.array([surface_margin_m, min_chord_m, edge_margin_m])
    if not np.isfinite(margins).all() or np.any(margins < 0):
        raise ValueError("Visibility margins must be finite and nonnegative")
    points = np.asarray(candidate_xyz_world, dtype=np.float64)
    blocked = np.zeros(len(points), dtype=bool)
    if not len(points) or not boxes:
        return blocked
    origin = np.asarray(camera_origin_world, dtype=np.float64)
    rays = points - origin
    lengths = np.linalg.norm(rays, axis=1)
    directions = np.divide(rays, lengths[:, None], out=np.zeros_like(rays),
                           where=lengths[:, None] > 0)
    max_length = lengths.max()

    for center, axes, half_size, radius in boxes:
        inner_size = half_size - edge_margin_m
        to_center = center - origin
        center_distance = np.linalg.norm(to_center)
        if np.any(inner_size <= 0) or center_distance - radius >= max_length:
            continue
        local_origin = -to_center @ axes
        if np.all(np.abs(local_origin) <= half_size):
            continue

        # Broad phase against a sphere enclosing the rotated box.
        along = np.einsum("ij,j->i", directions, to_center)
        sphere_nearest = center_distance - radius
        sphere_hit = ((along > -radius)
                      & (along * along >= center_distance ** 2 - radius ** 2)
                      & (lengths > sphere_nearest))
        indices = np.flatnonzero(sphere_hit & ~blocked)
        if not indices.size:
            continue

        local_dir = directions[indices] @ axes
        parallel = np.abs(local_dir) < 1e-10
        inv = np.divide(1.0, local_dir, out=np.zeros_like(local_dir), where=~parallel)
        side = np.sign(local_dir)
        # For a parallel axis the ray stays at local_origin on that axis.
        inside_parallel = np.all(~parallel | (np.abs(local_origin) < inner_size), axis=1)
        inner_entry = np.where(parallel, -np.inf, (-side * inner_size - local_origin) * inv).max(axis=1)
        inner_exit = np.where(parallel, np.inf, (side * inner_size - local_origin) * inv).min(axis=1)
        outer_exit = np.where(parallel, np.inf, (side * half_size - local_origin) * inv).min(axis=1)
        chord = inner_exit - np.maximum(inner_entry, 0.0)
        blocked[indices] = (inside_parallel & (chord > 0) & (chord >= min_chord_m)
                            & (lengths[indices] > outer_exit + surface_margin_m))
    return blocked
