#!/bin/bash
set -e

cd /workspace/PX4-Autopilot

# Set Gazebo real-time factor (1.0 = real-time so sim time matches wall-clock time)
sed -i 's/<real_time_factor>[^<]*<\/real_time_factor>/<real_time_factor>1.0<\/real_time_factor>/g' \
    /workspace/PX4-Autopilot/Tools/simulation/gz/worlds/default.sdf

echo "Starting Interceptor (Instance 0, UDP 14540) with monocular camera..."
PX4_SYS_AUTOSTART=4001 \
PX4_SIM_MODEL=gz_x500_mono_cam \
PX4_GZ_MODEL_POSE="0,0,0.5,0,0,0" \
./build/px4_sitl_default/bin/px4 -i 0 > /tmp/px4_interceptor.log 2>&1 &

# Wait briefly until the Gazebo server has booted
sleep 10

echo "Starting Target Drone (Instance 1, UDP 14541)..."
PX4_GZ_STANDALONE=1 \
PX4_SYS_AUTOSTART=4001 \
PX4_SIM_MODEL=gz_x500 \
PX4_GZ_MODEL_POSE="8,0,0.5,0,0,0" \
./build/px4_sitl_default/bin/px4 -i 1 > /tmp/px4_target.log 2>&1 &

# Compile the C++ camera bridge only if the binary is missing or outdated
if [ ! -f /workspace/sim/gz_cam_bridge ] || [ /workspace/sim/gz_cam_bridge.cpp -nt /workspace/sim/gz_cam_bridge ]; then
    echo "Compiling gz_cam_bridge..."
    g++ -O2 /workspace/sim/gz_cam_bridge.cpp -o /workspace/sim/gz_cam_bridge $(pkg-config --cflags --libs gz-transport12 gz-msgs9)
fi

echo "Starting camera bridge on TCP 5558..."
/workspace/sim/gz_cam_bridge /camera > /tmp/cam_bridge.log 2>&1 &

echo "Both drones running. Tailing Interceptor log..."
tail -f /tmp/px4_interceptor.log
