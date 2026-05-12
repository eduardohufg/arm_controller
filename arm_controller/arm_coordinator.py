"""
Arm Coordinator Node
Receives raw joint angles from teleop, calculates synchronized velocities
so all joints arrive at their targets simultaneously, then publishes
angles + velocities to the CTRE and EPOS controller nodes.
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64
import math


class ArmCoordinator(Node):
    def __init__(self):
        super().__init__('arm_coordinator')

        # ------------------------------------------------------------------
        # Parameters
        # ------------------------------------------------------------------
        self.declare_parameter('sync_rate', 20.0)          # Hz
        self.declare_parameter('min_time', 0.1)            # minimum move time (s)
        self.declare_parameter('deadband_deg', 0.5)        # ignore moves smaller than this

        # Joint 1 (CTRE TalonSRX - Motion Magic)
        # ticks/100ms units for MotionCruiseVelocity
        self.declare_parameter('j1_counts_per_deg', 1998.0 / 175.0)
        self.declare_parameter('j1_max_velocity', 30.0)
        self.declare_parameter('j1_min_velocity', 1.0)

        # Joint 2 (EPOS4 - PPM trapezoidal)
        # counts/s units for profile velocity
        self.declare_parameter('j2_counts_per_deg', 864000.0 / 150.0)
        self.declare_parameter('j2_max_velocity', 500.0)
        self.declare_parameter('j2_min_velocity', 50.0)

        # Joint 3 (EPOS4 - PPM trapezoidal)
        self.declare_parameter('j3_counts_per_deg', 864000.0 / 150.0)
        self.declare_parameter('j3_max_velocity', 500.0)
        self.declare_parameter('j3_min_velocity', 50.0)

        # Joint 4 (CTRE TalonSRX - Motion Magic)
        self.declare_parameter('j4_counts_per_deg', (3618.0 - 205.0) / 300.0)
        self.declare_parameter('j4_max_velocity', 30.0)
        self.declare_parameter('j4_min_velocity', 3.0)

        sync_rate = self.get_parameter('sync_rate').get_parameter_value().double_value
        self.min_time = self.get_parameter('min_time').get_parameter_value().double_value
        self.deadband = self.get_parameter('deadband_deg').get_parameter_value().double_value

        # ------------------------------------------------------------------
        # Joint config
        # ------------------------------------------------------------------
        self.joints = {}
        for jname, prefix in [('joint1', 'j1'), ('joint2', 'j2'),
                               ('joint3', 'j3'), ('joint4', 'j4')]:
            self.joints[jname] = {
                'counts_per_deg': self.get_parameter(
                    f'{prefix}_counts_per_deg').get_parameter_value().double_value,
                'max_velocity': self.get_parameter(
                    f'{prefix}_max_velocity').get_parameter_value().double_value,
                'min_velocity': self.get_parameter(
                    f'{prefix}_min_velocity').get_parameter_value().double_value,
                'current_deg': 0.0,
                'target_deg': 0.0,
                'updated': False,
            }

        # ------------------------------------------------------------------
        # Subscribers: raw targets from teleop
        # ------------------------------------------------------------------
        self.create_subscription(
            Float64, '/arm_teleop/joint1_raw', self._make_cb('joint1'), 10)
        self.create_subscription(
            Float64, '/arm_teleop/joint2_raw', self._make_cb('joint2'), 10)
        self.create_subscription(
            Float64, '/arm_teleop/joint3_raw', self._make_cb('joint3'), 10)
        self.create_subscription(
            Float64, '/arm_teleop/joint4_raw', self._make_cb('joint4'), 10)

        # ------------------------------------------------------------------
        # Publishers: synchronized angles + velocities to controllers
        # ------------------------------------------------------------------
        # Angles (to both CTRE and EPOS nodes)
        self.pub_angle = {
            'joint1': self.create_publisher(Float64, '/arm_teleop/joint1', 10),
            'joint2': self.create_publisher(Float64, '/arm_teleop/joint2', 10),
            'joint3': self.create_publisher(Float64, '/arm_teleop/joint3', 10),
            'joint4': self.create_publisher(Float64, '/arm_teleop/joint4', 10),
        }

        # Velocities (CTRE joints use separate velocity topics)
        self.pub_vel = {
            'joint1': self.create_publisher(Float64, '/arm_sync/joint1_velocity', 10),
            'joint2': self.create_publisher(Float64, '/arm_sync/joint2_velocity', 10),
            'joint3': self.create_publisher(Float64, '/arm_sync/joint3_velocity', 10),
            'joint4': self.create_publisher(Float64, '/arm_sync/joint4_velocity', 10),
        }

        # ------------------------------------------------------------------
        # Sync timer
        # ------------------------------------------------------------------
        self.create_timer(1.0 / sync_rate, self.sync_loop)

        self.get_logger().info(
            f'Arm coordinator ready | rate={sync_rate}Hz | '
            f'deadband={self.deadband}° | min_time={self.min_time}s')

    # ------------------------------------------------------------------
    # Callback factory
    # ------------------------------------------------------------------
    def _make_cb(self, joint_name):
        def callback(msg: Float64):
            self.joints[joint_name]['target_deg'] = msg.data
            self.joints[joint_name]['updated'] = True
        return callback

    # ------------------------------------------------------------------
    # Synchronization loop
    # ------------------------------------------------------------------
    def sync_loop(self):
        # Check if any joint was updated
        any_updated = any(j['updated'] for j in self.joints.values())
        if not any_updated:
            return

        # Reset update flags
        for j in self.joints.values():
            j['updated'] = False

        # 1. Calculate distance (in counts) for each joint
        distances_counts = {}
        for name, j in self.joints.items():
            dist_deg = abs(j['target_deg'] - j['current_deg'])
            distances_counts[name] = dist_deg * j['counts_per_deg']

        # 2. Calculate time each joint needs at max velocity
        times = {}
        for name, j in self.joints.items():
            if distances_counts[name] < (self.deadband * j['counts_per_deg']):
                times[name] = 0.0
            else:
                # For trapezoidal profiles, the actual time is longer than
                # distance/velocity due to accel/decel ramps. We use a 1.2x
                # factor as approximation. Tune this based on your system.
                times[name] = (distances_counts[name] / j['max_velocity']) * 1.2

        # 3. The slowest joint dictates the total time
        max_time = max(times.values())
        max_time = max(max_time, self.min_time)

        # 4. Calculate synchronized velocity for each joint
        sync_velocities = {}
        for name, j in self.joints.items():
            if distances_counts[name] < (self.deadband * j['counts_per_deg']):
                # Joint barely needs to move
                sync_velocities[name] = j['max_velocity']
            else:
                # Scale velocity so this joint also takes max_time
                vel = (distances_counts[name] / max_time) * 1.2
                vel = max(j['min_velocity'], min(j['max_velocity'], vel))
                sync_velocities[name] = vel

        # 5. Publish angles and velocities
        for name in self.joints:
            angle_msg = Float64()
            angle_msg.data = self.joints[name]['target_deg']
            self.pub_angle[name].publish(angle_msg)

            vel_msg = Float64()
            vel_msg.data = sync_velocities[name]
            self.pub_vel[name].publish(vel_msg)

        # 6. Update current position estimate
        for name in self.joints:
            self.joints[name]['current_deg'] = self.joints[name]['target_deg']

        self.get_logger().debug(
            f'Sync: T={max_time:.2f}s | '
            f'v1={sync_velocities["joint1"]:.1f} '
            f'v2={sync_velocities["joint2"]:.1f} '
            f'v3={sync_velocities["joint3"]:.1f} '
            f'v4={sync_velocities["joint4"]:.1f}')


def main(args=None):
    rclpy.init(args=args)
    node = ArmCoordinator()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()