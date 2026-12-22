import os
from glob import glob
from setuptools import setup

package_name = 'shell_car_model'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name, glob('launch/*.py')),
        (os.path.join('share', package_name, 'models'), glob('models/*.pt')),
        ('share/' + package_name + '/urdf/', glob('urdf/*')),
        ('share/' + package_name + '/world/', glob('world/*')),
        ('share/' + package_name + '/rviz/', glob('rviz/*')),
        ('share/' + package_name + '/meshes/collision/', glob('meshes/collision/*')),
        ('share/' + package_name + '/meshes/visual/', glob('meshes/visual/*')),
        ('share/' + package_name + '/config/', glob('config/*')),
        ('share/' + package_name + '/track/meshes/', glob('track/meshes/*')),
        ('share/' + package_name + '/track/', glob('track/model.sdf')),
        ('share/' + package_name + '/track/', glob('track/model.config')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='ros-industrial',
    maintainer_email='olmer@gmail.com',
    description='Shell Urban Simulator and ASU Perception Package',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'processing = shell_car_model.processing:main',
            'projection = shell_car_model.projection:main',
            'yolo_node = shell_car_model.yolo_node:main',
            'yolo_webcam_node = shell_car_model.yolo_webcam:main',
            'camera_wrapper = shell_car_model.camera_wrapper:main',
            'lane_detection = shell_car_model.lane_detection_node:main',
            'zed_adapter = shell_car_model.zed_adapter:main',
            
            'obstacles_webcam_test = shell_car_model.obstacles_webcam_test:main',
            'obstacles = shell_car_model.obstacles:main',

        ],
    },
)
