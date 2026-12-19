# Autonomous Racing Final Project — Track 4
**Student:** sarker md siam  
**Simulator:** AutoDRIVE Simulator (F1TENTH, `Track4_Sim`) + ROS 2 Humble  

## Repository Structure
```text
final_project/
├── mapping/            # SLAM Toolbox configuration & launch file
├── path_planning/      # Dijkstra global path planner on 2D occupancy grid
├── path_smoothing/     # PCHIP spline path smoother
├── controller/         # Individual Pure Pursuit + PID lap controller
├── maps/               # Occupancy grid map (.pgm / .yaml)
├── waypoints/          # Raw (Dijkstra) and smoothed (PCHIP) waypoints (.csv)
├── scripts/            # Test runner & rosbag2 recording script
├── rosbags/            # Recorded ROS 2 bags
├── videos/             # Lap timing & demo videos
└── docs/               # Plots and documentation
```

## 1. Mapping (SLAM Toolbox)
- **File:** [`mapping/mapping.launch.py`](mapping/mapping.launch.py), [`mapping/slam_toolbox_params.yaml`](mapping/slam_toolbox_params.yaml)
- Uses `slam_toolbox` (`async_slam_toolbox_node`) with `/autodrive/f1tenth_1/lidar` and odometry TF to build the 2D occupancy grid map (`maps/F1tenth_Map_walled.pgm` / `.yaml`).

## 2. Global Path Planning (Dijkstra)
- **File:** [`path_planning/dijkstra_planner.py`](path_planning/dijkstra_planner.py)
- Loads the occupancy grid, inflates obstacles by 0.25 m (5 cells at 0.05 m/cell) for vehicle clearance, and runs 8-connected Dijkstra's algorithm to produce `waypoints/raw_path.csv`.

## 3. Path Smoothing (PCHIP)
- **File:** [`path_smoothing/pchip_smoother.py`](path_smoothing/pchip_smoother.py)
- Downsamples the grid-staircase raw path and applies Piecewise Cubic Hermite Interpolating Polynomial (`PchipInterpolator`) parameterized by arc length to produce `waypoints/smoothed_path.csv` without overshoot.

## 4. Trajectory Tracking Controller (Pure Pursuit + PID)
- **File:** [`controller/rahman_lap_controller.py`](controller/rahman_lap_controller.py)
- **Lateral control:** Adaptive Pure Pursuit (`lookahead = lookahead_min + gain * speed`).
- **Longitudinal control:** Curvature-aware target speed + PID with feedforward (`0.16 * target_speed`).
- **Lap timing:** Automatically detects start/finish line crossings, prints each lap time and the fastest lap time, and stops cleanly after reaching the target lap count.

## 5. Running Tests & Recording Rosbag
```bash
chmod +x scripts/run_tests_and_record.sh

# Test 1: 10 laps without collision (stability profile)
./scripts/run_tests_and_record.sh stability

# Test 2: Fastest lap (fast profile)
./scripts/run_tests_and_record.sh fast
```
