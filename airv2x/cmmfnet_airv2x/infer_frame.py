"""Predict ego-frame boxes from one AirV2X timestamp of RGB, LiDAR and calibration."""

import argparse
from collections import OrderedDict
import json
from pathlib import Path

import numpy as np
import torch

from opencood.data_utils.pre_processor import build_preprocessor
from opencood.data_utils.post_processor import build_postprocessor
from opencood.hypes_yaml.yaml_utils import load_pickle
from opencood.utils import airv2x_utils, pcd_utils
from opencood.utils.transformation_utils import get_abs_world_pose

from .dataset import AirV2XCMMFNet
from .evaluate import fingerprint, to_device
from .model import AirV2XCMMFNetModel


class SensorFrameReader(AirV2XCMMFNet):
    """Single-frame deployment reader; initialization does not scan a dataset split."""

    def __init__(self, config):
        self.params = config
        self.train = False
        self.agent_order = ["vehicle", "rsu", "drone"]
        args = config["fusion"]["args"]
        self.aug = dict(vehicle=args["veh_data_aug_conf"], rsu=args["rsu_data_aug_conf"],
                        drone=args["drone_data_aug_conf"])
        self.pre_processor = build_preprocessor(config["preprocess"], train=False)
        self.post_processor = build_postprocessor(config["postprocess"], dataset="airv2x", train=False)
        self.anchors = self.post_processor.generate_anchor_box().astype(np.float32)

    def batch(self, frame, ego_id):
        frame = Path(frame)
        directories = {}
        metadata = {}
        for folder in sorted(frame.glob("agent_*")):
            if not folder.is_dir():
                continue
            i = airv2x_utils.parse_agent_idx(str(folder))
            if i in directories:
                raise ValueError("Duplicate AirV2X agent ID %d" % i)
            directories[i] = folder
            metadata[i] = load_pickle(str(folder / "metadata.pkl"))
        if ego_id not in metadata or metadata[ego_id]["agent_type"] != "vehicle":
            raise ValueError("Ego must identify a vehicle present in %s" % frame)

        ego = metadata[ego_id]
        ego_body = ego["odometry"]["ego_pos"]
        # Match the target grid used by native generate_object_center_airv2x.
        # The actual sensor mounts use the rigid transforms in _sensor_sample.
        ego_grid_pose = get_abs_world_pose(ego["lidar"]["lidar_pose"], ego_body)
        records = OrderedDict()
        for i, m in metadata.items():
            distance = np.linalg.norm(np.asarray(m["odometry"]["ego_pos"][:3]) - ego_body[:3])
            records[i] = {frame.name: {"agent_type": m["agent_type"]}, "ego": i == ego_id,
                          "distance_to_ego": float(distance)}
        # BaseDataset rotates the ordered single-scene index to the first
        # vehicle before applying a requested ego. Ties inherit this order.
        while metadata[next(iter(records))]["agent_type"] != "vehicle":
            records.move_to_end(next(iter(records)))
        records.move_to_end(ego_id, last=False)
        selected = self._select_agents_before_loading(records, frame.name)

        base, camera_paths = OrderedDict(), {}
        inventories = dict(vehicle=airv2x_utils.VEHICLE_FILES, rsu=airv2x_utils.RSU_FILES,
                           drone=airv2x_utils.DRONE_FILES)
        for i in selected:
            folder, m = directories[i], metadata[i]
            kind = m["agent_type"]
            intrinsic, extrinsic = airv2x_utils.get_ex_intrinsic(m)
            lidar_file = folder / "lidar.pcd"
            if not lidar_file.is_file():
                raise FileNotFoundError(str(lidar_file))
            base[i] = dict(
                ego=i == ego_id, agent_type=kind, metadata_path=str(folder / "metadata.pkl"),
                params=dict(odometry=m["odometry"], lidar=m["lidar"], delay_ego_lidar_pose=ego_grid_pose,
                            delay_intrinsic=intrinsic, delay_extrinsic=extrinsic),
                lidar_np=pcd_utils.pcd_to_np(str(lidar_file), correct_coordinate_system=
                                             self.params.get("correct_lidar_coordinate_system", False)))
            camera_paths[i] = [str(folder / name) for name in inventories[kind] if name.endswith("_camera.png")]
        sample = self._sensor_sample(base, camera_paths, frame.parent.name, frame.name)
        batch = self._collate_sensors([sample])
        batch.update(anchor_box=torch.from_numpy(self.anchors), transformation_matrix=torch.eye(4))
        return {"ego": batch}


def predict_frame(config, checkpoint, frame, ego_id, device):
    device = torch.device(device)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device.index)
    payload = torch.load(str(checkpoint), map_location="cpu")
    if payload["config_hash"] != fingerprint(config):
        raise ValueError("Checkpoint and run config do not match")
    model = AirV2XCMMFNetModel(config["model"]["args"], initialize_backbone=False)
    model.load_state_dict(payload["model"], strict=True)
    epoch = payload["epoch"]
    del payload
    model.to(device).eval()
    reader = SensorFrameReader(config)
    with torch.no_grad():
        batch = to_device(reader.batch(frame, ego_id), device)
        out = model(batch["ego"])
        boxes, scores = reader.post_processor.post_process(batch, {"ego": out})
    return dict(protocol=config["protocol"], epoch=epoch, frame=Path(frame).name, ego_id=ego_id,
                agent_ids=batch["ego"]["agent_ids"][0], coordinate_frame="native_ego_lidar_grid",
                corners_m=[] if boxes is None else boxes.cpu().tolist(),
                scores=[] if scores is None else scores.cpu().tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="Frozen config.json from the run")
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--frame", required=True, type=Path, help="Directory containing agent_* folders")
    parser.add_argument("--ego-id", required=True, type=int)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    prediction = predict_frame(json.loads(args.config.read_text(encoding="utf-8")), args.checkpoint,
                               args.frame, args.ego_id, args.device)
    args.output.write_text(json.dumps(prediction, allow_nan=False) + "\n", encoding="utf-8")
