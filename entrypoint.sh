#!/usr/bin/env bash
set -e

MODE="${1:-}"

case "$MODE" in
  ping)
    cat << 'JSON'
{
  "protocol_version": "1.0",
  "supported_tasks": ["T2", "T3", "T4", "T5"],
  "self_trained_rl": true,
  "preferred_speed_mps": 0.30
}
JSON
    exit 0
    ;;
  T2)
    source /opt/ros/humble/setup.bash
    source /opt/unitree_ws/install/setup.bash
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    echo "Starting task T2..." >&2
    exec python3 /home/participant/safety_block.py
    ;;
  T4)
    source /opt/ros/humble/setup.bash
    source /opt/unitree_ws/install/setup.bash
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    echo "Starting task T4..." >&2
    exec python3 /home/participant/odom_node.py --ros-args -p use_sim_time:=true
    ;;
  T3)
    source /opt/ros/humble/setup.bash
    source /opt/unitree_ws/install/setup.bash
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    echo "Starting task T3..." >&2
    exec python3 /home/participant/t3_node.py
    ;;
  T5)
    source /opt/ros/humble/setup.bash
    source /opt/unitree_ws/install/setup.bash
    export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
    echo "Starting task T5..." >&2
    exec ros2 launch /home/participant/t5/bringup.launch.py
    ;;
  *)
    echo "Unknown argument: $MODE" >&2
    exit 1
    ;;
esac
