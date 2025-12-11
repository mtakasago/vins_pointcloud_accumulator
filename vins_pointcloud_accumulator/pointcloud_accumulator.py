#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import PointCloud, PointCloud2, PointField, ChannelFloat32
from geometry_msgs.msg import Point32
from nav_msgs.msg import Odometry
import sensor_msgs_py.point_cloud2 as pc2
import numpy as np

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
        self.declare_parameter('publish_rate', 2.0)  # Hz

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
        self.current_pos = None

        # QoS設定
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
            durability=DurabilityPolicy.VOLATILE
        )

        # Subscriber - PointCloudを使用
        self.pc_sub = self.create_subscription(
            PointCloud,  # PointCloud2ではなくPointCloud
            self.pc_topic,
            self.pointcloud_callback,
            qos_profile)

        self.odom_sub = self.create_subscription(
            Odometry,
            self.odom_topic,
            self.odometry_callback,
            qos_profile)

        # Publisher - PointCloud2で出力（RVizで表示しやすい）
        self.accumulated_pub = self.create_publisher(
            PointCloud2,
            self.output_topic,
            10)

        # パブリッシュタイマー
        self.publish_timer = self.create_timer(
            1.0 / self.publish_rate,
            self.publish_accumulated_cloud)

        self.get_logger().info('='*50)
        self.get_logger().info('VINS点群累積ノード起動')
        self.get_logger().info(f'入力点群: {self.pc_topic} (PointCloud形式)')
        self.get_logger().info(f'入力オドメトリ: {self.odom_topic}')
        self.get_logger().info(f'出力点群: {self.output_topic} (PointCloud2形式)')
        self.get_logger().info(f'最大点数: {self.max_points}')
        self.get_logger().info(f'ボクセルサイズ: {self.voxel_size}m')
        self.get_logger().info(f'出力フレーム: {self.output_frame}')
        self.get_logger().info('='*50)

    def odometry_callback(self, msg):
        """オドメトリから現在位置を取得"""
        self.current_pos = msg.pose.pose.position

    def pointcloud_callback(self, msg):
        """PointCloud形式の点群を受信して累積"""
        if self.current_pos is None:
            self.get_logger().warn('オドメトリ未受信', throttle_duration_sec=5.0)
            return

        if len(msg.points) == 0:
            return

        # 現在位置
        pos_x = self.current_pos.x
        pos_y = self.current_pos.y
        pos_z = self.current_pos.z

        new_points = 0

        # PointCloud形式から点を取得
        for point in msg.points:
            # ローカル座標
            local_x = point.x
            local_y = point.y
            local_z = point.z

            # ワールド座標に変換（並進のみ）
            world_x = local_x + pos_x
            world_y = local_y + pos_y
            world_z = local_z + pos_z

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
                f'累積点数: {len(self.accumulated_points)} (+{new_points}新規, 受信{len(msg.points)}点)',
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

        # PointCloud2メッセージを作成
        header = self.get_clock().now().to_msg()

        fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]

        # create_cloud関数を使用
        pc2_msg = pc2.create_cloud(header, fields, points_array)
        pc2_msg.header.frame_id = self.output_frame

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
