import os
from glob import glob
from setuptools import setup

package_name = 'shell_car_model'

def files_only(pattern):
    return [f for f in glob(pattern) if os.path.isfile(f)]

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), files_only('launch/*.py')),
        (os.path.join('share', package_name, 'models'), files_only('models/*.pt')),
        ('share/' + package_name + '/urdf/', files_only('urdf/*')),
        ('share/' + package_name + '/world/', files_only('world/*')),
        ('share/' + package_name + '/rviz/', files_only('rviz/*')),
        ('share/' + package_name + '/meshes/collision/', files_only('meshes/collision/*')),
        ('share/' + package_name + '/meshes/visual/', files_only('meshes/visual/*')),
        ('share/' + package_name + '/competition_markings/', files_only('competition_markings/*')),
        ('share/' + package_name + '/config/', files_only('config/*')),
        ('share/' + package_name + '/track/meshes/', files_only('track/meshes/*')),
        ('share/' + package_name + '/track/', files_only('track/model.sdf')),
        ('share/' + package_name + '/track/', files_only('track/model.config')),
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
            'zed_adapter = shell_car_model.zed_adapter:main',
            'processing = shell_car_model.processing:main',
            'obstacles = shell_car_model.obstacles:main',
            'projection = shell_car_model.projection:main',
        ],
    },
)
