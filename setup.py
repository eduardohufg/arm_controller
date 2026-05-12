from setuptools import find_packages, setup
import os
from glob import glob

package_name = 'arm_controller'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.[pxy][yma]*'))),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='eduardohufg',
    maintainer_email='eduardochavezmartin10@gmail.com',
    description='TODO: Package description',
    license='Apache-2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'arm_coordinator = arm_controller.arm_coordinator:main',
            'cartesian_interpolator = arm_controller.cartesian_interpolator:main',
            'cartesian_jog = arm_controller.cartesian_jog:main',
            'arm_manager = arm_controller.arm_manager:main',
            'arm_simulator = arm_controller.arm_simulator:main',
        ],
    },
)
