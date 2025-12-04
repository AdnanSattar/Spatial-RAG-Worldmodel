# ROS2 Humble Docker Image for Spatial-RAG Latent Publisher
# 
# Build: docker build -t spatial-rag-ros2 -f ros2_ws/Dockerfile .
# Run:   docker run --rm -it spatial-rag-ros2

FROM ros:humble-ros-base

ENV DEBIAN_FRONTEND=noninteractive
ENV ROS_DISTRO=humble

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-colcon-common-extensions \
    python3-rosdep \
    ros-humble-cv-bridge \
    ros-humble-image-transport \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies for the world model
RUN pip3 install --no-cache-dir \
    torch \
    torchvision \
    numpy \
    pillow

# Create workspace
WORKDIR /ros2_ws

# Copy ROS2 package source
COPY ros2_ws/src /ros2_ws/src

# Copy the core src library for model imports
COPY src /ros2_ws/src/spatial_rag_ros/spatial_rag_src
ENV PYTHONPATH="${PYTHONPATH}:/ros2_ws/src/spatial_rag_ros"

# Install ament_cmake for CMake-based packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    ros-${ROS_DISTRO}-ament-cmake \
    && rm -rf /var/lib/apt/lists/*

# Build the ROS2 package
RUN /bin/bash -c "source /opt/ros/${ROS_DISTRO}/setup.bash && \
    colcon build --symlink-install"

# Copy artifacts if available
COPY artifacts /ros2_ws/artifacts

# Setup entrypoint
COPY ros2_ws/ros_entrypoint.sh /ros_entrypoint.sh
RUN chmod +x /ros_entrypoint.sh

ENTRYPOINT ["/ros_entrypoint.sh"]
CMD ["ros2", "launch", "spatial_rag_ros", "latent_publisher.launch.py"]

