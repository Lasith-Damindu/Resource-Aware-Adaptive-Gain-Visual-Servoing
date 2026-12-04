#!/usr/bin/env bash
# Run INSIDE the container: build the workspace and launch Gazebo + RA-AVS.
#   ./start_sim.sh                              balanced policy, circular target
#   ./start_sim.sh policy:=accuracy scenario:=3 ship-like motion
#   ./start_sim.sh controller:=fixed            fixed-gain A/B baseline
set -eo pipefail
source /opt/ros/jazzy/setup.bash
export GZ_SIM_RESOURCE_PATH="${GZ_SIM_RESOURCE_PATH}:/root/ros_workspace/src/"
cd /root/ros_workspace
colcon build --symlink-install
source install/setup.bash
exec ros2 launch ra_avs main.launch.py "$@"
