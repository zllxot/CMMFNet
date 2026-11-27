# -*- coding: utf-8 -*-
# Author: Runsheng Xu <rxx3386@ucla.edu>, Hao Xiang <haxiang@g.ucla.edu>,
# License: TDG-Attribution-NonCommercial-NoDistrib


import importlib


def build_component(section: dict, package: str):
    name = section["core_method"]
    module = importlib.import_module(f"opencood.{package}.{name}")
    for cls_name, cls in vars(module).items():
        if cls_name.lower() == name.replace("_", "").lower():
            return cls(section["args"])
    raise ValueError(f"Missing class for {name} in {module.__name__}")


def create_model(config: dict):
    return build_component(config["model"], "models")


def create_loss(config: dict):
    return build_component(config["loss"], "loss")


def to_device(inputs, device):
    if isinstance(inputs, list):
        return [to_device(x, device) for x in inputs]
    elif isinstance(inputs, dict):
        return {k: to_device(v, device) for k, v in inputs.items()}
    else:
        if isinstance(inputs, int) or isinstance(inputs, float) \
                or isinstance(inputs, str):
            return inputs
        return inputs.to(device)
