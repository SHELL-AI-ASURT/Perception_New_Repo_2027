# Perception Stack

ROS 2 perception components for the Shell autonomous vehicle project.

This repository contains lane-detection components and external
perception model integrations.

The focus is on perception implementation, model integration,
and deployment preparation. General simulator installation
instructions are maintained separately.

## Repository Components

- **Lane Detection:** ROS 2 lane-detection implementation.
- **YOLOPv2 ROS:** ROS 2 integration for drivable-area segmentation.
- **YOLOPv2 Upstream:** Official external model source managed
  as a Git submodule.

Each component can maintain its own README with implementation
and usage instructions.

---

# External Model Integration: YOLOPv2

YOLOPv2 is an external deep-learning model integrated into this
repository through a ROS 2 package.

Official repository:
https://github.com/CAIC-AD/YOLOPv2

The integration currently focuses on drivable-area segmentation.

## 1. Clone the Repository

Clone the repository with its submodules:

```bash
git clone --recurse-submodules -b feature/lane-detection \
  https://github.com/SHELL-AI-ASURT/Perception_New_Repo_2027.git

cd Perception_New_Repo_2027
```

If the repository was already cloned:

```bash
git submodule update --init --recursive
```

The upstream model source is located at:

```text
third_party/YOLOPv2/
```

The submodule pins a specific upstream commit to keep the model
source consistent across team members.

## 2. Download Model Weights

Download the official YOLOPv2 checkpoint from:

https://github.com/CAIC-AD/YOLOPv2/releases

Expected filename:

```text
yolopv2.pt
```

Keep the checkpoint outside the Git repository.

For example:

```bash
mkdir -p ~/models/yolopv2
```

Place the downloaded checkpoint inside this directory.

Model weights are not committed to Git. Each developer or deployment
environment must obtain the checkpoint separately.

For Docker deployment, the checkpoint can be mounted into the
container and its container-side path supplied to the ROS node.

## 3. Dependencies

The ROS integration requires:

- ROS 2 Humble
- Python
- PyTorch
- Compatible torchvision
- OpenCV
- NumPy
- cv_bridge

Install ROS and system dependencies:

```bash
sudo apt update
sudo apt install ros-humble-cv-bridge python3-opencv python3-numpy
```

Install PyTorch and torchvision using the official installation guide:

https://pytorch.org/get-started/locally/

Choose versions compatible with the target machine and its hardware.

The current integration defaults to CPU inference. CUDA can be used
when the target machine has a compatible CUDA-enabled PyTorch setup.

## 4. Build the ROS Package

From the ROS 2 workspace root:

```bash
source /opt/ros/humble/setup.bash

rosdep install --from-paths src --ignore-src -r -y

colcon build --packages-select yolopv2_ros

source install/setup.bash
```

## 5. Run the Model

Example launch command:

```bash
ros2 launch yolopv2_ros yolopv2.launch.py \
  weights_path:=/home/$USER/models/yolopv2/yolopv2.pt \
  yolopv2_repo:=$PWD/third_party/YOLOPv2 \
  device:=cpu
```

For a compatible CUDA environment, use:

```bash
device:=cuda
```

## 6. ROS Interface

| Direction | Topic | Message Type |
|---|---|---|
| Input | `/camera/rgb/image` | `sensor_msgs/msg/Image` |
| Output | `/yolopv2/drivable_area` | `sensor_msgs/msg/Image` (`mono8`) |

The output is a binary drivable-area mask:

- `0`: Background / non-drivable area
- `255`: Drivable area

The output preserves the input image dimensions and message header.

Check the output topic:

```bash
ros2 topic info /yolopv2/drivable_area
ros2 topic hz /yolopv2/drivable_area
```

Visualize the mask:

```bash
rqt_image_view /yolopv2/drivable_area
```

## 7. Implementation Notes

- The official model source is included as a Git submodule.
- Model weights are downloaded separately.
- The model is loaded once when the ROS node starts.
- CPU inference is the current default.
- The current ROS wrapper publishes drivable-area segmentation only.
- It does not currently publish lane-line segmentation or object
  detection results.
- Inference runs synchronously in the image callback, so processing
  speed depends on the target hardware.

## Validation

The ROS package has passed Python syntax checks and a colcon build.

End-to-end inference requires the official checkpoint and a compatible
PyTorch/torchvision installation.

## References

- YOLOPv2: https://github.com/CAIC-AD/YOLOPv2
- YOLOPv2 Releases: https://github.com/CAIC-AD/YOLOPv2/releases
- PyTorch: https://pytorch.org/get-started/locally/
