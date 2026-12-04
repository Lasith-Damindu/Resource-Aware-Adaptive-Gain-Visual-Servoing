from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'ra_avs'

setup(
    name=package_name,
    version='2.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'models'), glob('models/*.npz')),
    ],
    install_requires=['setuptools', 'numpy'],
    extras_require={'baselines': ['torch'], 'figures': ['matplotlib']},
    zip_safe=True,
    maintainer='Lasith Damindu',
    maintainer_email='lasithdamindu2001new@gmail.com',
    description='Resource-aware adaptive-gain IBVS: learned 10-parameter gain policy, target-'
                'motion feed-forward, depth fusion and event-triggered processing (CPU only).',
    license='MIT',
    tests_require=['pytest'],
    entry_points={'console_scripts': [
        'ra_avs_servo = ra_avs.ros.servo_node:main',
        'target_mover = ra_avs.ros.target_mover:main',
    ]},
)
