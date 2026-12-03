"""AirV2X intermediate-fusion samples for the RGB + LiDAR CMMFNet."""

from bisect import bisect_right
from collections import OrderedDict, defaultdict

import numpy as np
import torch
from PIL import Image

from opencood.data_utils import datasets
from opencood.data_utils.datasets.airv2x.intermediate_fusion_dataset import IntermediateFusionDatasetAirv2x
from opencood.utils import airv2x_utils, camera_utils, pcd_utils
from opencood.utils.transformation_utils import x_to_world

from .geometry import depth_edges, project_depth, vehicle_boxes_in_ego


CAMERA_COUNTS = {"vehicle": 6, "rsu": 4, "drone": 1}


class AirV2XCMMFNet(IntermediateFusionDatasetAirv2x):
    def __init__(self, params, visualize=False, train=True):
        super().__init__(params, visualize, train)
        if self.async_flag or self.loc_err_flag or self.ego_type != "vehicle":
            raise ValueError("CMMFNet protocols require synchronous sensors and a vehicle ego")
        self.aug = dict(vehicle=self.veh_data_aug_conf, rsu=self.rsu_data_aug_conf,
                        drone=self.drone_data_aug_conf)
        self.anchors = self.post_processor.generate_anchor_box().astype(np.float32)

    def _select_agents_before_loading(self, records, timestamp):
        ranges = {"vehicle": datasets.VEH_COM_RANGE, "rsu": datasets.RSU_COM_RANGE,
                  "drone": datasets.DRONE_COM_RANGE}
        selected = OrderedDict()
        for kind in self.agent_order:
            distances = [(i, r["distance_to_ego"]) for i, r in records.items()
                         if r[timestamp]["agent_type"] == kind
                         and (r["ego"] or r["distance_to_ego"] <= ranges[kind])]
            _, ids = airv2x_utils.get_smallest_k_indices(
                distances, self.params["train_params"]["max_cav"][kind])
            for i in ids:
                selected[i] = records[i]
        return selected

    def _read_frame(self, idx):
        scenario = bisect_right(self.len_record, idx)
        offset = self.len_record[scenario - 1] if scenario else 0
        records = self.scenario_database[scenario]
        timestamp = self.return_timestamp_key(records, idx - offset)
        self.shuffle_ego()
        ego = self.calc_dist_to_ego(records, timestamp)
        selected = self._select_agents_before_loading(records, timestamp)
        base = OrderedDict()
        for agent_id, record in selected.items():
            frame = record[timestamp]
            base[agent_id] = dict(
                ego=record["ego"], agent_type=frame["agent_type"],
                metadata_path=frame["metadata_path"],
                params=self.reform_param(record, ego, timestamp, timestamp, self.cur_ego_pose_flag),
                lidar_np=pcd_utils.pcd_to_np(frame["lidars"][0],
                    correct_coordinate_system=self.correct_lidar_coordinate_system))
        return base, scenario, timestamp

    def _view(self, rgb_path, intrinsic, cam_to_ego, kind, augment):
        cfg = self.aug[kind]
        augmentation = camera_utils.sample_augmentation(cfg, augment)
        with Image.open(rgb_path) as opened:
            if opened.size != (cfg["W"], cfg["H"]):
                raise ValueError("Image dimension mismatch in %s" % rgb_path)
            images, rot, trans = camera_utils.img_transform(
                [opened.convert("RGB")], torch.eye(2), torch.zeros(2), *augmentation
            )
        post_rot, post_trans = torch.eye(3), torch.zeros(3)
        post_rot[:2, :2], post_trans[:2] = rot, trans
        return dict(imgs=camera_utils.normalize_img(images[0]),
                    intrins=torch.from_numpy(intrinsic.astype(np.float32)),
                    cam_to_ego=torch.from_numpy(cam_to_ego.astype(np.float32)),
                    post_rots=post_rot, post_trans=post_trans)

    def __getitem__(self, idx):
        base, scenario, timestamp = self._read_frame(idx)
        paths = {i: self.scenario_database[scenario][i][timestamp]["cameras"] for i in base}
        ego_id = next(iter(base))
        sample = self._sensor_sample(base, paths, scenario, timestamp)
        pose = base[ego_id]["params"]["delay_ego_lidar_pose"]
        boxes, mask, object_ids, classes = self.post_processor.generate_object_center_airv2x(
            [base[ego_id]], pose)
        keep = [i for i, label in enumerate(classes) if label in self.params["vehicle_class_ids"]]
        boxes[:len(keep)] = boxes[keep]
        boxes[len(keep):] = 0
        mask[:] = 0
        mask[:len(keep)] = 1
        object_ids = [object_ids[i] for i in keep]
        classes = [classes[i] for i in keep]
        sample.update(object_bbx_center=boxes, object_bbx_mask=mask, object_ids=object_ids, class_ids=classes)
        if self.train:
            sample["label_dict"] = self.post_processor.generate_label(
                gt_box_center=boxes, mask=mask, anchors=self.anchors)
        return {"ego": sample}

    def _sensor_sample(self, base, camera_paths, scenario, timestamp):
        ids = list(base)
        kinds = [base[i]["agent_type"] for i in ids]
        ego_id = ids[0]
        if not base[ego_id]["ego"]:
            raise ValueError("AirV2X grouping must start with the ego vehicle")
        ego_params = base[ego_id]["params"]
        pose = ego_params["delay_ego_lidar_pose"]
        # Keep the exact grid in which the native postprocessor defines its GT.
        # lidar_pose is a mount relative to the body, including on the ego car.
        world_to_grid = np.linalg.inv(x_to_world(pose))
        lidar_to_grid = []
        for i in ids:
            params = base[i]["params"]
            body_to_world = x_to_world(params["odometry"]["ego_pos"])
            lidar_to_body = x_to_world(params["lidar"]["lidar_pose"])
            lidar_to_grid.append((world_to_grid @ body_to_world @ lidar_to_body).astype(np.float32))
        occluders = (vehicle_boxes_in_ego(ego_params["objects"], world_to_grid)
                     if self.train else {})
        clouds, voxels = [], []
        for i, kind, transform in zip(ids, kinds, lidar_to_grid):
            points = base[i]["lidar_np"]
            if kind == "vehicle":
                points = pcd_utils.mask_ego_points(points)
            points[:, :3] = points[:, :3] @ transform[:3, :3].T + transform[:3, 3]
            if self.train:
                clouds.append(points)
            crop = pcd_utils.mask_points_by_range(points, self.params["preprocess"]["cav_lidar_range"])
            if self.train:
                crop = pcd_utils.shuffle_points(crop)
            voxels.append(self.pre_processor.preprocess(np.ascontiguousarray(crop)))
        if self.train:
            merged = np.concatenate([p[:, :3] for p in clouds], axis=0)
            offsets = np.cumsum([0] + [len(p) for p in clouds])
        images = defaultdict(list)
        for j, (i, kind) in enumerate(zip(ids, kinds)):
            params = base[i]["params"]
            intrinsics, extrinsics = params["delay_intrinsic"], params["delay_extrinsic"]
            lidar_to_ego = lidar_to_grid[j]
            paths = camera_paths[i]
            if len(paths) != CAMERA_COUNTS[kind] or len(intrinsics) != len(paths):
                raise ValueError("Missing calibrated RGB view at %s" % base[i]["metadata_path"])
            cfg = self.aug[kind]
            blockers = [box for key, box in occluders.items() if kind != "vehicle" or key != str(i)]
            for view_idx, path in enumerate(paths):
                optical_to_ego = lidar_to_ego @ camera_utils.ue4_to_lss(extrinsics[view_idx])
                v = self._view(path, intrinsics[view_idx], optical_to_ego, kind,
                               augment=self.train)
                v["agent_indices"] = torch.tensor(j)
                if self.train:
                    labels = project_depth(
                        merged, offsets[j:j + 2], optical_to_ego, intrinsics[view_idx],
                        v["post_rots"].numpy(), v["post_trans"].numpy(), (cfg["W"], cfg["H"]),
                        cfg["final_dim"], depth_edges(kind), blockers)
                    v["depth_targets"] = torch.from_numpy(labels)
                images[kind].append(v)
        meta_path = base[ego_id]["metadata_path"]
        return dict(processed_lidar=voxels, image_inputs=images, record_len=len(ids), anchor_box=self.anchors,
                    metadata_path=meta_path, ego_id=ego_id, agent_ids=ids,
                    scenario_index=scenario, timestamp_key=timestamp)

    def _collate_sensors(self, samples):
        nodes = [node for sample in samples for node in sample["processed_lidar"]]
        voxels = self.merge_features_to_dict(nodes, sensor="lidar")
        groups = defaultdict(lambda: defaultdict(list))
        offset = 0
        for sample in samples:
            for kind, views in sample["image_inputs"].items():
                for view in views:
                    for key, value in view.items():
                        groups[kind][key].append(value + offset if key == "agent_indices" else value)
            offset += sample["record_len"]
        images = {k: {key: torch.stack(values) for key, values in group.items()}
                  for k, group in groups.items()}
        ego = dict(processed_lidar=self.pre_processor.collate_batch(voxels), image_inputs=images,
                   record_len=torch.tensor([s["record_len"] for s in samples], dtype=torch.int64),
                   metadata_path_list=[s["metadata_path"] for s in samples])
        for key in ("agent_ids", "ego_id", "scenario_index", "timestamp_key"):
            ego[key] = [s[key] for s in samples]
        return ego

    def collate_batch_train(self, batch):
        samples = [item["ego"] for item in batch]
        ego = self._collate_sensors(samples)
        if self.train:
            ego["label_dict"] = self.post_processor.collate_batch([s["label_dict"] for s in samples])
        for key in ("object_bbx_center", "object_bbx_mask"):
            ego[key] = torch.as_tensor(np.stack([s[key] for s in samples]), dtype=torch.float32)
        for key in ("object_ids", "class_ids"):
            ego[key] = [s[key] for s in samples]
        return {"ego": ego}
