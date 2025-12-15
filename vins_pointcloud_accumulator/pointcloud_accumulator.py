#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import PointCloud, PointCloud2, PointField
from std_msgs.msg import Header
from nav_msgs.msg import Odometry
import sensor_msgs_py.point_cloud2 as pc2
import numpy as np
from scipy.spatial.transform import Rotation

class VinsPointCloudAccumulator(Node):
    def __init__(self):
        super().__init__('vins_pointcloud_accumulator')

        # パラメータ宣言
        self.declare_parameter('max_points', 500000)
        self.declare_parameter('voxel_size', 0.05)
        self.declare_parameter('point_cloud_topic', '/vins_estimator/point_cloud')
        self.declare_parameter('odometry_topic', '/vins_estimator/odometry')
        self.declare_parameter('output_topic', '/accumulated_pointcloud')
        self.declare_parameter('output_frame', 'world')
        self.declare_parameter('publish_rate', 2.0)

        # パラメータ取得
        self.max_points = self.get_parameter('max_points').value
        self.voxel_size = self.get_parameter('voxel_size').value
        self.pc_topic = self.get_parameter('point_cloud_topic').value
        self.odom_topic = self.get_parameter('odometry_topic').value
        self.output_topic = self.get_parameter('output_topic').value
        self.output_frame = self.get_parameter('output_frame').value
        self.publish_rate = self.get_parameter('publish_rate').value

        # データ保存
        self.accumulated_points = []
        self.voxel_map = {}
        self.current_pose = None  # 位置と姿勢の両方を保存

        # QoS設定
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            durability=DurabilityPolicy.VOLATILE
        )

        # Subscriber
        self.pc_sub = self.create_subscription(
            PointCloud,
            self.pc_topic,
            self.pointcloud_callback,
            qos_profile)

        self.odom_sub = self.create_subscription(
            Odometry,
            self.odom_topic,
            self.odometry_callback,
            qos_profile)

        # Publisher
        self.accumulated_pub = self.create_publisher(
            PointCloud2,
            self.output_topic,
            10)

        # パブリッシュタイマー
        self.publish_timer = self.create_timer(
            1.0 / self.publish_rate,
            self.publish_accumulated_cloud)

        self.get_logger().info('='*50)
        self.get_logger().info('VINS点群累積ノード起動（回転変換対応版）')
        self.get_logger().info(f'入力点群: {self.pc_topic}')
        self.get_logger().info(f'入力オドメトリ: {self.odom_topic}')
        self.get_logger().info(f'出力点群: {self.output_topic}')
        self.get_logger().info(f'最大点数: {self.max_points}')
        self.get_logger().info(f'ボクセルサイズ: {self.voxel_size}m')
        self.get_logger().info('='*50)

    def odometry_callback(self, msg):
        """オドメトリから現在の位置と姿勢を取得"""
        self.current_pose = msg.pose.pose

    def quaternion_to_rotation_matrix(self, quat):
        """クォータニオンから回転行列を計算"""
        # scipy.spatial.transform.Rotationを使用
        r = Rotation.from_quat([quat.x, quat.y, quat.z, quat.w])
        return r.as_matrix()

    def pointcloud_callback(self, msg):
        """PointCloud形式の点群を受信して累積"""
        if self.current_pose is None:
            self.get_logger().warn('オドメトリ未受信', throttle_duration_sec=5.0)
            return

        if len(msg.points) == 0:
            return

        # 現在の位置と姿勢
        pos = self.current_pose.position
        ori = self.current_pose.orientation

        # クォータニオンから回転行列を取得
        R = self.quaternion_to_rotation_matrix(ori)

        # 並進ベクトル
        t = np.array([pos.x, pos.y, pos.z])

        new_points = 0

        # 各点を変換
        for point in msg.points:
            # ローカル座標
            p_local = np.array([point.x, point.y, point.z])

            # ワールド座標に変換: p_world = R * p_local + t
            p_world = R @ p_local + t

            world_x, world_y, world_z = p_world[0], p_world[1], p_world[2]

            # ボクセルインデックス
            voxel_idx = self.get_voxel_index(world_x, world_y, world_z)

            # 重複チェック
            if voxel_idx not in self.voxel_map:
                self.voxel_map[voxel_idx] = True
                self.accumulated_points.append([world_x, world_y, world_z])
                new_points += 1

        # 点数制限
        if len(self.accumulated_points) > self.max_points:
            num_to_remove = len(self.accumulated_points) - self.max_points

            # 古い点を削除
            for i in range(num_to_remove):
                old_point = self.accumulated_points[i]
                old_voxel = self.get_voxel_index(old_point[0], old_point[1], old_point[2])
                if old_voxel in self.voxel_map:
                    del self.voxel_map[old_voxel]

            self.accumulated_points = self.accumulated_points[num_to_remove:]

        if new_points > 0:
            self.get_logger().info(
                f'累積点数: {len(self.accumulated_points)} (+{new_points}新規)',
                throttle_duration_sec=2.0)

    def get_voxel_index(self, x, y, z):
        """ボクセルインデックスを計算"""
        vx = int(np.floor(x / self.voxel_size))
        vy = int(np.floor(y / self.voxel_size))
        vz = int(np.floor(z / self.voxel_size))
        return (vx, vy, vz)

    def publish_accumulated_cloud(self):
        """累積点群をPointCloud2形式でパブリッシュ"""
        if len(self.accumulated_points) == 0:
            return

        # numpy配列に変換
        points_array = np.array(self.accumulated_points, dtype=np.float32)

        # Headerを作成
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.output_frame

        # フィールド定義
        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]

        # PointCloud2メッセージを作成
        pc2_msg = pc2.create_cloud(header, fields, points_array)

        self.accumulated_pub.publish(pc2_msg)

def main(args=None):
    rclpy.init(args=args)
    node = VinsPointCloudAccumulator()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info('ノードを終了します')
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
