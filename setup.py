# -*- coding: utf-8 -*-
# Based on OpenCOOD by Runsheng Xu and Hao Xiang.
# License: TDG-Attribution-NonCommercial-NoDistrib

from pathlib import Path

from Cython.Build import cythonize
import numpy
from setuptools import find_packages, setup


root = Path(__file__).parent
setup(
    name="cmmfnet",
    version="0.1.0",
    description="Collaborative multimodal 3D object detection on OPV2V",
    license="See LICENSE",
    license_files=["LICENSE"],
    packages=find_packages(),
    package_data={"opencood.hypes_yaml": ["*.yaml"], "opencood.utils": ["box_overlaps.pyx"]},
    ext_modules=cythonize("opencood/utils/box_overlaps.pyx", language_level=3),
    include_dirs=[numpy.get_include()],
    install_requires=(root / "requirements.txt").read_text().splitlines(),
)
