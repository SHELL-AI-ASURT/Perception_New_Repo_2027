FROM ros:humble-ros-base

ENV DEBIAN_FRONTEND=noninteractive

# Install Python & ROS 2 dependencies required by the 4 LiDAR nodes
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-colcon-common-extensions \
    python3-numpy \
    python3-scipy \
    ros-humble-geometry-msgs \
    ros-humble-sensor-msgs \
    ros-humble-sensor-msgs-py \
    ros-humble-std-msgs \
    ros-humble-visualization-msgs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ros2_ws

# Copy only the lightweight package metadata, launch files, and the 4 LiDAR nodes
COPY src/shell_car_model/package.xml /ros2_ws/src/shell_car_model/package.xml
COPY src/shell_car_model/setup.py /ros2_ws/src/shell_car_model/setup.py
COPY src/shell_car_model/setup.cfg /ros2_ws/src/shell_car_model/setup.cfg
COPY src/shell_car_model/resource /ros2_ws/src/shell_car_model/resource
COPY src/shell_car_model/launch /ros2_ws/src/shell_car_model/launch
COPY src/shell_car_model/shell_car_model /ros2_ws/src/shell_car_model/shell_car_model

# Build the ROS 2 workspace inside the image
RUN /bin/bash -c "source /opt/ros/humble/setup.bash && colcon build"

# Set up container entrypoint
COPY lidar_docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

# Velodyne UDP data port
EXPOSE 2368/udp

ENTRYPOINT ["/entrypoint.sh"]
CMD ["ros2", "launch", "shell_car_model", "lidar_nodes_launch.py"]
