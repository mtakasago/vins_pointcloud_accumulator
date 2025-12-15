from setuptools import setup
import os
from glob import glob

package_name = 'vins_pointcloud_accumulator'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools', 'numpy', 'scipy'],
    zip_safe=True,
    maintainer='your_name',
    maintainer_email='your_email@example.com',
    description='VINS-Fusion pointcloud accumulator for RViz visualization',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'pointcloud_accumulator = vins_pointcloud_accumulator.pointcloud_accumulator:main',
        ],
    },
)
