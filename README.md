How to run asu_perception_team.zip:
1. Install dependencies (once):
pip install ultralytics "numpy==1.26.4" "setuptools==69.5.1"
2. Extract into your ROS 2 workspace src/ folder and build:
unzip asu_perception_team.zip -d ~/shell_urban_simulator/src/
cd ~/shell_urban_simulator && colcon build --packages-select asu_perception && source install/setup.bash
3. Run all 4 perception nodes (with Gazebo playing):
ros2 launch asu_perception perception_launch.py
(Or test standalone with a webcam: ros2 run asu_perception yolo_webcam_node)
