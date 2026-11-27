"""Generate train-only depth targets at the Lift-Splat-Shoot feature grid."""

from typing import Iterable, Optional, Tuple

import numpy as np
import torch

from opencood.utils.depth_visibility import occluded_by_vehicles
from opencood.utils.pcd_utils import mask_ego_points
from opencood.utils.transformation_utils import x_to_world


def lidar_in_world(agent: dict) -> np.ndarray:
    lidar_to_world = x_to_world(agent["params"]["lidar_pose"]).astype(np.float32)
    lidar_xyz = mask_ego_points(agent["lidar_np"])[:, :3].astype(np.float32)
    return lidar_xyz @ lidar_to_world[:3, :3].T + lidar_to_world[:3, 3]


def merge_lidar_in_world(agents: Iterable[dict]) -> np.ndarray:
    return np.concatenate([lidar_in_world(agent) for agent in agents], axis=0)


def project_depth_targets(
    world_xyz: np.ndarray,
    camera_to_world: np.ndarray,
    intrinsic: np.ndarray,
    post_rot: np.ndarray,
    post_trans: np.ndarray,
    image_size: Tuple[int, int],
    output_size: Tuple[int, int],
    feature_size: Tuple[int, int],
    depth_edges: np.ndarray,
    *,
    vehicle_boxes=None,
    self_point_range: Optional[Tuple[int, int]] = None,
) -> torch.Tensor:
    """Project returns to the depth grid, optionally filtering other vehicles' returns.

    self_point_range is the half-open interval of world_xyz produced by the
    vehicle carrying this camera. These points bypass the vehicle-box filter.
    """
    if (vehicle_boxes is None) != (self_point_range is None):
        raise ValueError("vehicle_boxes and self_point_range must be supplied together")
    width, height = image_size
    output_h, output_w = output_size
    feature_h, feature_w = feature_size
    camera_rotation = camera_to_world[:3, :3]
    relative_xyz = world_xyz - camera_to_world[:3, 3]
    depth = relative_xyz @ camera_rotation[:, 2]
    in_front = (depth > 0) & (depth < depth_edges[-1])

    camera_xyz = relative_xyz[in_front] @ camera_rotation
    image_xyz = camera_xyz @ intrinsic.T
    image_xy = image_xyz[:, :2] / image_xyz[:, 2:3]
    in_image = (
        (image_xy[:, 0] >= 0)
        & (image_xy[:, 0] < width)
        & (image_xy[:, 1] >= 0)
        & (image_xy[:, 1] < height)
    )
    output_xy = image_xy[in_image] @ post_rot.T + post_trans
    output_depth = depth[in_front][in_image]
    in_crop = (
        (output_xy[:, 0] >= 0)
        & (output_xy[:, 0] < output_w)
        & (output_xy[:, 1] >= 0)
        & (output_xy[:, 1] < output_h)
    )
    if vehicle_boxes is not None:
        start, stop = self_point_range
        if not 0 <= start <= stop <= len(world_xyz):
            raise ValueError("self_point_range is outside the supplied point cloud")
        # Keep the source indices through both image masks so each camera
        # protects its own LiDAR even when its CAV is not the ego vehicle.
        source_index = np.flatnonzero(in_front)[in_image]
        remote_rows = np.flatnonzero(in_crop & ((source_index < start) | (source_index >= stop)))
        blocked = occluded_by_vehicles(
            camera_to_world[:3, 3], world_xyz[source_index[remote_rows]], vehicle_boxes
        )
        in_crop[remote_rows[blocked]] = False
    # Match the centers from LiftSplatShoot.create_frustum's linspace.
    x_scale = (feature_w - 1) / max(output_w - 1, 1)
    y_scale = (feature_h - 1) / max(output_h - 1, 1)
    x = np.rint(output_xy[in_crop, 0] * x_scale).astype(np.intp).clip(0, feature_w - 1)
    y = np.rint(output_xy[in_crop, 1] * y_scale).astype(np.intp).clip(0, feature_h - 1)
    nearest = np.full(feature_h * feature_w, np.inf, dtype=np.float32)
    np.minimum.at(nearest, y * feature_w + x, output_depth[in_crop])

    valid = (nearest >= depth_edges[0]) & (nearest < depth_edges[-1])
    targets = np.full(nearest.shape, -1, dtype=np.int64)
    targets[valid] = np.searchsorted(depth_edges, nearest[valid], side="right") - 1
    return torch.from_numpy(targets.reshape(feature_h, feature_w))
