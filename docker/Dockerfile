# RA-AVS: ROS 2 Jazzy + Gazebo + MoveIt Servo in a browser desktop (noVNC).
# Runtime needs no GPU and no deep-learning framework.
FROM tiryoh/ros2-desktop-vnc:jazzy

# Set to true to also install PyTorch (CPU) for reproducing the v1 CAQL baselines.
ARG INSTALL_BASELINES=false
ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PIP_BREAK_SYSTEM_PACKAGES=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        git nano python3-pip \
        ros-jazzy-rviz2 ros-jazzy-ros-gz ros-jazzy-gz-ros2-control \
        ros-jazzy-ros2-control ros-jazzy-ros2-controllers \
        ros-jazzy-ur-description ros-jazzy-ur-robot-driver ros-jazzy-ur-controllers \
        ros-jazzy-joint-state-publisher ros-jazzy-xacro ros-jazzy-urdf ros-jazzy-cv-bridge \
        ros-jazzy-moveit-configs-utils ros-jazzy-moveit-kinematics ros-jazzy-moveit-planners \
        ros-jazzy-moveit-planners-chomp ros-jazzy-moveit-ros-move-group \
        ros-jazzy-moveit-ros-visualization ros-jazzy-moveit-servo \
        ros-jazzy-moveit-simple-controller-manager ros-jazzy-warehouse-ros-sqlite \
        ros-jazzy-realsense2-description ros-jazzy-robotiq-description \
        ros-jazzy-robotiq-controllers ros-jazzy-pick-ik \
    && rm -rf /var/lib/apt/lists/*

# OpenCV with the aruco/AprilTag detector API (>= 4.7); numpy < 2 matches Ubuntu's cv_bridge.
RUN python3 -m pip install "numpy<2" "opencv-contrib-python-headless>=4.8,<4.11" matplotlib pytest \
    && if [ "$INSTALL_BASELINES" = "true" ]; then \
         python3 -m pip install --index-url https://download.pytorch.org/whl/cpu torch; fi

# world.sdf references /root/ros_workspace; the repository is mounted at /root/RA-AVS.
RUN ln -s /root/RA-AVS/ros_ws /root/ros_workspace && \
    mkdir -p /home/ubuntu && touch /home/ubuntu/.bashrc && \
    echo 'if [ -n "$DISPLAY" ]; then xhost +SI:localuser:root >/dev/null 2>&1; fi' >> /home/ubuntu/.bashrc && \
    printf '%s\n' 'source /opt/ros/jazzy/setup.bash' \
      'export GZ_SIM_RESOURCE_PATH=${GZ_SIM_RESOURCE_PATH}:/root/ros_workspace/src/' \
      '[ -f /root/ros_workspace/install/setup.bash ] && source /root/ros_workspace/install/setup.bash' \
      >> /root/.bashrc
WORKDIR /root/RA-AVS
