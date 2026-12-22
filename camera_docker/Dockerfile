FROM ros:humble-ros-base

ENV DEBIAN_FRONTEND=noninteractive

# System and ROS packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-pip \
    python3-numpy \
    python3-opencv \
    ros-humble-cv-bridge \
    ros-humble-vision-msgs \
    ros-humble-message-filters \
    && rm -rf /var/lib/apt/lists/*

# PyTorch for YOLOPv2 (these versions support Humble's Python 3.10)
RUN pip3 install --no-cache-dir \
    torch==2.14.1 torchvision==0.29.1 \
    numpy==1.26.4 setuptools==79.0.1 "packaging>=24"

# Team code
WORKDIR /ros2_ws
COPY src ./src
COPY third_party ./third_party
RUN . /opt/ros/humble/setup.sh && \
    colcon build --packages-select lane_detection yolopv2_ros shell_car_model

# Start command
COPY camera_docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
ENTRYPOINT ["/entrypoint.sh"]
CMD ["ros2", "launch", "shell_car_model", "camera_launch.py"]
