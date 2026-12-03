"""Geometry shared by the AirV2X camera lift, collaborative depth supervision."""

import numpy as np

from .depth_visibility import VehicleBox, occluded_by_vehicles


def depth_edges(agent_type):
    """Left bin edges used by LSS, followed by the exclusive far bound."""
    if agent_type == "drone":
        return np.linspace(6, 150, 145, dtype=np.float32)
    if agent_type not in ("vehicle", "rsu"):
        raise ValueError("Unknown AirV2X platform: %s" % agent_type)
    k = np.arange(49, dtype=np.float64)
    return (2 + 48 * k * (k + 1) / (48 * 49)).astype(np.float32)


def vehicle_boxes_in_ego(objects, world_to_ego):
    from opencood.utils.transformation_utils import x_to_world

    boxes = {}
    for object_id, actor in objects.items():
        if actor["class"] not in (3, 4, 5, 6):
            continue
        # AirV2X's box_utils.project_world_objects_airv2x adds the encoded
        # center offset in world axes before applying the box orientation.
        pose = np.asarray(actor["location"], dtype=np.float64).copy()
        pose[:3] += actor["center"][:3]
        box_to_ego = world_to_ego @ x_to_world(pose)
        half_size = np.asarray(actor["extent"], dtype=np.float64)
        if not np.isfinite(box_to_ego).all() or not (half_size > 0).all():
            raise ValueError("Invalid AirV2X vehicle occluder %s" % object_id)
        boxes[str(object_id)] = VehicleBox(
            box_to_ego[:3, 3], box_to_ego[:3, :3], half_size, np.linalg.norm(half_size)
        )
    return boxes


def project_depth(points, owner, cam_to_ego, intrinsic, post_rot, post_trans,
                  image_size, output_size, edges, boxes):
    """Rasterize actual camera-axis depths after removing occluded peer returns.

    All input points and boxes use the ego LiDAR frame. owner is the half-open
    slice of points belonging to the node carrying the target camera.
    """
    height, width = output_size
    fh, fw = height // 8, width // 8
    origin = cam_to_ego[:3, 3]
    xyz = (points - origin) @ cam_to_ego[:3, :3]
    indices = np.flatnonzero((xyz[:, 2] > 0) & (xyz[:, 2] < edges[-1]))
    uvz = xyz[indices] @ intrinsic.T
    uv = uvz[:, :2] / uvz[:, 2:]
    inside = ((uv >= 0) & (uv < image_size)).all(axis=1)
    indices = indices[inside]
    uv = uv[inside] @ post_rot[:2, :2].T + post_trans[:2]
    inside = ((uv >= 0) & (uv < [width, height])).all(axis=1)
    uv = uv[inside]
    indices = indices[inside]
    xy = np.rint(uv * [(fw - 1) / (width - 1), (fh - 1) / (height - 1)]).astype(np.intp)
    cells = xy[:, 1].clip(0, fh - 1) * fw + xy[:, 0].clip(0, fw - 1)
    is_self = (indices >= owner[0]) & (indices < owner[1])
    keep = np.ones(len(indices), dtype=bool)
    peer = np.flatnonzero(~is_self)
    keep[peer] = ~occluded_by_vehicles(origin, points[indices[peer]], boxes)

    depth = np.full(fh * fw, np.inf, dtype=np.float32)
    np.minimum.at(depth, cells[keep], xyz[indices[keep], 2])
    valid = (depth >= edges[0]) & (depth < edges[-1])
    labels = np.full(depth.shape, -1, dtype=np.int64)
    labels[valid] = np.searchsorted(edges, depth[valid], side="right") - 1
    return labels.reshape(fh, fw)
