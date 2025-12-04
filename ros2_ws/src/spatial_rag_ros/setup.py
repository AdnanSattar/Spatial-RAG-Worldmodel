"""Setup file for spatial_rag_ros ROS2 package."""

import os
from glob import glob

from setuptools import find_packages, setup

package_name = "spatial_rag_ros"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        # Include launch files
        (
            os.path.join("share", package_name, "launch"),
            glob(os.path.join("launch", "*launch.[pxy][yma]*")),
        ),
        # Include config files
        (
            os.path.join("share", package_name, "config"),
            glob(os.path.join("config", "*.yaml")),
        ),
    ],
    install_requires=[
        "setuptools",
        "torch",
        "numpy",
        "pillow",
    ],
    zip_safe=True,
    maintainer="Spatial-RAG Team",
    maintainer_email="spatial-rag@example.com",
    description="ROS2 node for Spatial-RAG World Model",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "latent_publisher = spatial_rag_ros.latent_node:main",
        ],
    },
)
