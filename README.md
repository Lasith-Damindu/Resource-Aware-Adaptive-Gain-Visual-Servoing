# Resource-Aware-Adaptive-Gain-Visual-Servoing-
Resource-aware adaptive-gain visual servoing for a UR5e in ROS 2 Jazzy. A 10-parameter gain policy trained with evolution strategies on CPU, plus motion feed-forward, event-triggered frame skipping and ROI AprilTag detection. No GPU or PyTorch at runtime. Simulation results: 31× less CPU per frame than an RL (CAQL) baseline.
