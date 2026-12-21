from glob import glob

from setuptools import setup

package_name = 'sensor_fusion'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.py')),
    ],
    install_requires=['setuptools', 'numpy'],
    zip_safe=True,
    maintainer='Anas',
    maintainer_email='todo@todo.todo',
    description='Lidar-camera late fusion: label lidar obstacles with YOLO classes',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'fusion_node = sensor_fusion.fusion_node:main',
            'fake_data_node = sensor_fusion.fake_data_node:main',
        ],
    },
)
