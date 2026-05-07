#!/usr/bin/env python3

from __future__ import annotations

import argparse
import time

import cv2
import numpy as np
import rclpy
import ros2_numpy as rnp
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Float32MultiArray

import instinct_onboard.robot_cfgs as robot_cfgs
from instinct_onboard.perception.soccer_ball import BallDetection, SoccerBallDetector
from instinct_onboard.ros_nodes.realsense import RealSenseRgbdCamera


def quat_wxyz_to_matrix(quat: tuple[float, float, float, float] | list[float]) -> np.ndarray:
    w, x, y, z = np.asarray(quat, dtype=np.float32)
    norm = float(np.sqrt(w * w + x * x + y * y + z * z))
    if norm < 1e-8:
        return np.eye(3, dtype=np.float32)
    w, x, y, z = w / norm, x / norm, y / norm, z / norm
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def build_camera_to_torso(robot_class_name: str) -> tuple[np.ndarray, np.ndarray]:
    transform = getattr(getattr(robot_cfgs, robot_class_name), "realsense_depth_link_transform")
    translation = np.asarray(transform["translation"], dtype=np.float32)
    rotation = quat_wxyz_to_matrix(transform["rotation"])
    return translation, rotation


class SoccerBallDetectionNode(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("soccer_ball_detection_node")
        self.args = args
        self.camera = RealSenseRgbdCamera(resolution=(args.width, args.height), fps=args.fps)
        self.detector = SoccerBallDetector(
            args.model,
            class_id=args.class_id,
            confidence_threshold=args.confidence,
            depth_window=args.depth_window,
            device=args.device,
        )
        self.camera_to_torso = build_camera_to_torso(args.robot_class_name)

        self.ball_array_pub = self.create_publisher(Float32MultiArray, "/soccer/ball_rel_torso", 10)
        self.ball_point_pub = self.create_publisher(PointStamped, "/soccer/ball_point_torso", 10)
        self.debug_image_pub = self.create_publisher(Image, "/soccer/ball_debug_image", 10) if args.debug_image else None

        self.timer = self.create_timer(1.0 / args.rate, self.timer_callback)
        self.frame_count = 0
        self.log_start = time.time()
        self.get_logger().info(
            "Soccer ball detector ready. Publishing /soccer/ball_rel_torso as [x, y, z, confidence]."
        )

    def timer_callback(self) -> None:
        camera_data = self.camera.get_camera_data()
        if camera_data is None:
            self.get_logger().warn("No RealSense RGB-D frame.", throttle_duration_sec=2.0)
            return

        color_rgb, depth_m = camera_data
        detection = self.detector.detect(
            color_rgb,
            depth_m,
            self.camera.color_intrinsics,
            camera_to_torso=self.camera_to_torso,
        )
        if detection is None or detection.position_torso is None:
            self.get_logger().info("No soccer ball detected.", throttle_duration_sec=1.0)
            if self.args.debug_image:
                self.publish_debug_image(color_rgb, None)
            return

        self.publish_detection(detection)
        if self.args.debug_image:
            self.publish_debug_image(color_rgb, detection)

        self.frame_count += 1
        if self.frame_count % max(1, self.args.print_interval) == 0:
            elapsed = max(1e-6, time.time() - self.log_start)
            pos = detection.position_torso
            self.get_logger().info(
                "Ball torso pos "
                f"x={pos[0]:.3f}, y={pos[1]:.3f}, z={pos[2]:.3f}, "
                f"conf={detection.confidence:.3f}, depth={detection.depth_m:.3f}, "
                f"rate={self.frame_count / elapsed:.2f} Hz"
            )
            self.frame_count = 0
            self.log_start = time.time()

    def publish_detection(self, detection: BallDetection) -> None:
        assert detection.position_torso is not None
        data = detection.position_torso.astype(np.float32).tolist() + [float(detection.confidence)]
        self.ball_array_pub.publish(Float32MultiArray(data=data))

        point = PointStamped()
        point.header.stamp = self.get_clock().now().to_msg()
        point.header.frame_id = "torso_link"
        point.point.x = float(detection.position_torso[0])
        point.point.y = float(detection.position_torso[1])
        point.point.z = float(detection.position_torso[2])
        self.ball_point_pub.publish(point)

    def publish_debug_image(self, color_rgb: np.ndarray, detection: BallDetection | None) -> None:
        assert self.debug_image_pub is not None
        debug = color_rgb.copy()
        if detection is not None:
            x0, y0, x1, y1 = detection.bbox_xyxy.astype(int).tolist()
            cv2.rectangle(debug, (x0, y0), (x1, y1), (0, 255, 0), 2)
            cv2.circle(debug, tuple(int(v) for v in detection.center_uv), 3, (255, 0, 0), -1)
        msg = rnp.msgify(Image, debug, encoding="rgb8")
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = "realsense_depth_link"
        self.debug_image_pub.publish(msg)

    def destroy_node(self) -> None:
        self.camera.stop()
        super().destroy_node()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect a soccer ball with YOLOv8 and RealSense RGB-D.")
    parser.add_argument("--model", required=True, help="YOLOv8 model path, e.g. /path/to/best.pt.")
    parser.add_argument("--class-id", type=int, default=None, help="Optional YOLO class id for the soccer ball.")
    parser.add_argument("--confidence", type=float, default=0.35, help="Detection confidence threshold.")
    parser.add_argument("--device", default=None, help="Ultralytics device, e.g. 0, cuda:0, cpu.")
    parser.add_argument("--width", type=int, default=640, help="RealSense RGB/depth width.")
    parser.add_argument("--height", type=int, default=480, help="RealSense RGB/depth height.")
    parser.add_argument("--fps", type=int, default=30, help="RealSense FPS.")
    parser.add_argument("--rate", type=float, default=15.0, help="Detection timer rate.")
    parser.add_argument("--depth-window", type=int, default=7, help="Median depth window around bbox center.")
    parser.add_argument("--robot-class-name", default="G1_29Dof_TorsoBase", help="Robot config class in robot_cfgs.py.")
    parser.add_argument("--debug-image", action="store_true", help="Publish /soccer/ball_debug_image.")
    parser.add_argument("--print-interval", type=int, default=15, help="Print one detection summary every N detections.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rclpy.init()
    node = SoccerBallDetectionNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()

