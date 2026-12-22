# yolopv2_ros

ROS 2 Humble Python package that subscribes to a camera image and publishes the
YOLOPv2 drivable-area segmentation mask.

## ROS interface

| Direction | Topic | Type |
|---|---|---|
| Input | `/camera/rgb/image` | `sensor_msgs/msg/Image` |
| Output | `/yolopv2/drivable_area` | `sensor_msgs/msg/Image` (`mono8`) |

The output is a binary mask at the input image's width and height:
- `0`: non-drivable/background
- `255`: drivable-area class

The input message header (timestamp and frame ID) is copied to the output.

## Requirements

- Ubuntu 22.04
- ROS 2 Humble
- `cv_bridge`, OpenCV, NumPy
- PyTorch compatible with the target Python/CUDA environment
- Official YOLOPv2 TorchScript checkpoint (`yolopv2.pt`)

Install ROS dependencies:

```bash
sudo apt update
sudo apt install ros-humble-cv-bridge python3-opencv python3-numpy
```

Install PyTorch separately for the target machine/container. Choose the PyTorch
build appropriate for that machine; do not pin the old versions in the
upstream YOLOPv2 `requirements.txt` blindly.

Download the official checkpoint from:
https://github.com/CAIC-AD/YOLOPv2/releases

Do not commit the checkpoint to Git. Store it in a model directory or mount it
into the Docker container.

## Build

Place this package inside your ROS 2 workspace `src/` directory:

```bash
cd ~/ros2_ws
source /opt/ros/humble/setup.bash
rosdep install --from-paths src --ignore-src -r -y
colcon build --packages-select yolopv2_ros
source install/setup.bash
```

## Run

Using launch arguments:

```bash
ros2 launch yolopv2_ros yolopv2.launch.py \
  weights_path:=/absolute/path/to/yolopv2.pt \
  device:=cpu
```

For a CUDA-enabled environment:

```bash
ros2 launch yolopv2_ros yolopv2.launch.py \
  weights_path:=/absolute/path/to/yolopv2.pt \
  device:=cuda
```

Or edit `config/params.yaml` and run the node with that parameter file.

## Verify

```bash
ros2 topic info /yolopv2/drivable_area
ros2 topic echo /yolopv2/drivable_area --once
```

Visualize the mask in RViz using an Image display, or inspect it with:

```bash
rqt_image_view /yolopv2/drivable_area
```

## Implementation notes

- The model is loaded once at node startup, not per frame.
- The node uses the official YOLOPv2 TorchScript output structure:
  `[pred, anchor_grid], seg, ll = model(input)`.
- Drivable-area extraction follows the upstream `driving_area_mask()` logic
  from `utils/utils.py` (crop `12:372`, bilinear upsample by 2, argmax).
- The resulting class mask is resized to the incoming camera dimensions using
  nearest-neighbour interpolation before publication.
- This package currently publishes drivable area only. Lane-line and object
  detection outputs are not published.
- Inference runs synchronously in the image callback. If the camera publishes
  faster than the selected device can process, messages may queue/drop; tune
  the camera rate or move inference to a worker queue for higher-rate systems.

## Upstream

Model and inference reference: https://github.com/CAIC-AD/YOLOPv2

YOLOPv2 upstream repository is released under the MIT License. Preserve its
license and attribution when redistributing upstream-derived code or weights.
