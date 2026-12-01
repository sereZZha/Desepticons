from pathlib import Path
import sys

from launch import LaunchDescription
from launch_ros.actions import Node

ROOT = Path(__file__).resolve().parent


def generate_launch_description():
    clock = {"use_sim_time": True}
    params = str(ROOT / "nav2.yaml")
    servers = [
        ("nav2_controller", "controller_server"),
        ("nav2_planner", "planner_server"),
        ("nav2_behaviors", "behavior_server"),
        ("nav2_bt_navigator", "bt_navigator"),
    ]
    nodes = [
        Node(executable=sys.executable, arguments=[str(ROOT.parent / "odom_node.py")],
             name="odom_node", parameters=[clock], output="screen"),
        Node(executable=sys.executable, arguments=[str(ROOT / "mapping.py")],
             name="t5_mapping", parameters=[clock], output="screen"),
        Node(executable=sys.executable, arguments=[str(ROOT / "aruco_node.py")],
             name="t5_aruco", parameters=[clock], output="screen"),
        Node(executable=sys.executable, arguments=[str(ROOT / "mission.py")],
             name="t5_mission", parameters=[clock], output="screen"),
    ]
    for package, name in servers:
        parameters = [params]
        if name == "bt_navigator":
            parameters.append({
                "default_nav_to_pose_bt_xml": str(ROOT / "navigate.xml"),
                "default_nav_through_poses_bt_xml": str(ROOT / "through.xml"),
            })
        nodes.append(Node(package=package, executable=name, namespace="t5_nav", name=name,
                          parameters=parameters, remappings=[("cmd_vel", "/cmd_vel")], output="screen"))
    nodes.append(Node(
        package="nav2_lifecycle_manager", executable="lifecycle_manager", namespace="t5_nav",
        name="lifecycle_manager", parameters=[clock, {
            "autostart": True, "node_names": [name for _, name in servers], "bond_timeout": 10.0,
        }], output="screen",
    ))
    return LaunchDescription(nodes)
