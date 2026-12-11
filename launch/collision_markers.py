"""Publish a world's collision mesh and floor plane as a latched RViz MarkerArray.

Usage: collision_markers.py <collision_mesh.obj> <ground_plane.json> [frame_id]
Topic: /gs2sdf/collision_markers
"""

import json
import sys
from pathlib import Path

import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from visualization_msgs.msg import Marker, MarkerArray


def marker(frame_id, marker_id, marker_type, rgba):
    m = Marker()
    m.header.frame_id = frame_id
    m.ns = "gs2sdf"
    m.id = marker_id
    m.type = marker_type
    m.action = Marker.ADD
    m.pose.orientation.w = 1.0
    m.color.r, m.color.g, m.color.b, m.color.a = rgba
    return m


def main():
    mesh_path = Path(sys.argv[1]).resolve()
    size_x, size_y = json.loads(Path(sys.argv[2]).read_text())["size_m"]
    frame_id = sys.argv[3] if len(sys.argv) > 3 else "gs_world"

    rclpy.init()
    node = rclpy.create_node("gs2sdf_collision_markers")
    publisher = node.create_publisher(
        MarkerArray, "/gs2sdf/collision_markers",
        QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))

    mesh = marker(frame_id, 0, Marker.MESH_RESOURCE, (0.3, 0.6, 1.0, 0.35))
    mesh.mesh_resource = f"file://{mesh_path}"
    mesh.scale.x = mesh.scale.y = mesh.scale.z = 1.0

    floor = marker(frame_id, 1, Marker.CUBE, (0.6, 0.55, 0.45, 0.35))
    floor.pose.position.z = -0.005
    floor.scale.x, floor.scale.y, floor.scale.z = size_x, size_y, 0.01

    publisher.publish(MarkerArray(markers=[mesh, floor]))
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
