"""
ROS2 Node: Cartesian Velocity Jog

Converts velocity commands (Twist) into incremental Cartesian position targets.
Integrates velocity over time and publishes to the cartesian interpolator's
direct target (bypassing trajectory interpolation for real-time jogging).

Usage:
  Publish a Twist to /cmd_vel/arm:
    linear.x  → velocity in X (m/s)
    linear.y  → velocity in Y (m/s)
    linear.z  → velocity in Z (m/s)
    angular.x → roll velocity (rad/s)
    angular.y → pitch velocity (rad/s)

Topic flow:
  /cmd_vel/arm (Twist) → [This node] → /arm_teleop/jointX_raw (Float64)
                                     ← /arm_feedback/jointX_deg (reads position)
                                     → /arm_cartesian/current_pose (publishes)
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Bool
from geometry_msgs.msg import Twist, Pose
import math
import time


class ArmKinematics:
    """Inverse and forward kinematics for a 5-DOF arm."""

    def __init__(self, l1: float, l2: float, l3: float, l4: float):
        self.l1 = l1
        self.l2 = l2
        self.l3 = l3
        self.l4 = l4

    def inverse(self, x: float, y: float, z: float,
                roll: float, pitch: float) -> dict:
        q1 = math.atan2(y, x)
        q5 = roll

        a = math.sqrt(x ** 2 + y ** 2) - self.l4 * math.cos(pitch)
        b = z - self.l4 * math.sin(pitch) - self.l1

        d = (a ** 2 + b ** 2 - self.l2 ** 2 - self.l3 ** 2) / \
            (2 * self.l2 * self.l3)

        if abs(d) > 1.0:
            return None

        d = max(-1.0, min(1.0, d))
        q3 = -math.atan2(math.sqrt(1 - d ** 2), d)
        q2 = math.atan2(b, a) - math.atan2(
            self.l3 * math.sin(q3),
            self.l2 + self.l3 * math.cos(q3))
        q4 = pitch - q2 - q3

        return {
            'q1': math.degrees(q1),
            'q2': math.degrees(q2),
            'q3': math.degrees(q3),
            'q4': math.degrees(q4),
            'q5': math.degrees(q5),
        }

    def forward(self, q1_deg: float, q2_deg: float, q3_deg: float,
                q4_deg: float, q5_deg: float) -> dict:
        q1 = math.radians(q1_deg)
        q2 = math.radians(q2_deg)
        q3 = math.radians(q3_deg)
        q4 = math.radians(q4_deg)

        pitch = q2 + q3 + q4
        r = (self.l2 * math.cos(q2) +
             self.l3 * math.cos(q2 + q3) +
             self.l4 * math.cos(pitch))

        x = r * math.cos(q1)
        y = r * math.sin(q1)
        z = (self.l1 +
             self.l2 * math.sin(q2) +
             self.l3 * math.sin(q2 + q3) +
             self.l4 * math.sin(pitch))

        return {
            'x': x, 'y': y, 'z': z,
            'roll': q5_deg,
            'pitch': pitch,
        }


class CartesianJogNode(Node):
    def __init__(self):
        super().__init__('cartesian_jog')

        # ---------------------------------------------------------------
        # Parameters
        # ---------------------------------------------------------------
        self.declare_parameter('l1', 0.10)
        self.declare_parameter('l2', 0.30)
        self.declare_parameter('l3', 0.30)
        self.declare_parameter('l4', 0.15)

        self.declare_parameter('control_rate', 50.0)       # Hz — integration rate
        self.declare_parameter('max_linear_vel', 0.2)      # m/s max
        self.declare_parameter('max_angular_vel', 0.5)     # rad/s max
        self.declare_parameter('deadzone', 0.001)          # ignore velocities below this
        self.declare_parameter('vel_timeout', 0.5)         # seconds — stop if no cmd received
        self.declare_parameter('feedback_timeout', 5.0)

        # Workspace limits (meters) — safety box
        self.declare_parameter('x_min', -1.0)
        self.declare_parameter('x_max', 1.0)
        self.declare_parameter('y_min', -1.0)
        self.declare_parameter('y_max', 1.0)
        self.declare_parameter('z_min', 0.0)
        self.declare_parameter('z_max', 1.0)
        self.declare_parameter('pitch_min', -1.57)   # rad
        self.declare_parameter('pitch_max', 1.57)

        l1 = self.get_parameter('l1').get_parameter_value().double_value
        l2 = self.get_parameter('l2').get_parameter_value().double_value
        l3 = self.get_parameter('l3').get_parameter_value().double_value
        l4 = self.get_parameter('l4').get_parameter_value().double_value
        self.control_rate = self.get_parameter('control_rate').get_parameter_value().double_value
        self.max_lin_vel = self.get_parameter('max_linear_vel').get_parameter_value().double_value
        self.max_ang_vel = self.get_parameter('max_angular_vel').get_parameter_value().double_value
        self.deadzone = self.get_parameter('deadzone').get_parameter_value().double_value
        self.vel_timeout = self.get_parameter('vel_timeout').get_parameter_value().double_value
        self.feedback_timeout = self.get_parameter('feedback_timeout').get_parameter_value().double_value

        self.workspace = {
            'x_min': self.get_parameter('x_min').get_parameter_value().double_value,
            'x_max': self.get_parameter('x_max').get_parameter_value().double_value,
            'y_min': self.get_parameter('y_min').get_parameter_value().double_value,
            'y_max': self.get_parameter('y_max').get_parameter_value().double_value,
            'z_min': self.get_parameter('z_min').get_parameter_value().double_value,
            'z_max': self.get_parameter('z_max').get_parameter_value().double_value,
            'pitch_min': self.get_parameter('pitch_min').get_parameter_value().double_value,
            'pitch_max': self.get_parameter('pitch_max').get_parameter_value().double_value,
        }

        self.kin = ArmKinematics(l1, l2, l3, l4)
        self.dt = 1.0 / self.control_rate

        # ---------------------------------------------------------------
        # State
        # ---------------------------------------------------------------
        self.current_joints = {'q1': None, 'q2': None, 'q3': None, 'q4': None, 'q5': 0.0}
        self.current_pose = None
        self.initialized = False
        self._fb_received = {'q1': False, 'q2': False, 'q3': False, 'q4': False}

        # Commanded velocity
        self.cmd_vx = 0.0
        self.cmd_vy = 0.0
        self.cmd_vz = 0.0
        self.cmd_vroll = 0.0
        self.cmd_vpitch = 0.0
        self.last_cmd_time = self.get_clock().now()

        # Track if we're actively jogging (for status)
        self.is_jogging = False

        # ---------------------------------------------------------------
        # Feedback subscribers
        # ---------------------------------------------------------------
        self.create_subscription(
            Float64, '/arm_feedback/joint1_deg', self._make_fb_cb('q1'), 10)
        self.create_subscription(
            Float64, '/arm_feedback/joint2_deg', self._make_fb_cb('q2'), 10)
        self.create_subscription(
            Float64, '/arm_feedback/joint3_deg', self._make_fb_cb('q3'), 10)
        self.create_subscription(
            Float64, '/arm_feedback/joint4_deg', self._make_fb_cb('q4'), 10)

        # ---------------------------------------------------------------
        # Velocity command subscriber
        # ---------------------------------------------------------------
        self.create_subscription(
            Twist, '/cmd_vel/arm', self.cb_cmd_vel, 10)

        # ---------------------------------------------------------------
        # Joint publishers (directly to coordinator, bypassing interpolator)
        # ---------------------------------------------------------------
        self.pub_joints = {
            'q1': self.create_publisher(Float64, '/arm_teleop/joint1_raw', 10),
            'q2': self.create_publisher(Float64, '/arm_teleop/joint2_raw', 10),
            'q3': self.create_publisher(Float64, '/arm_teleop/joint3_raw', 10),
            'q4': self.create_publisher(Float64, '/arm_teleop/joint4_raw', 10),
        }

        # Status publishers
        self.pub_pose = self.create_publisher(Pose, '/arm_jog/current_pose', 10)
        self.pub_is_jogging = self.create_publisher(Bool, '/arm_jog/is_jogging', 10)

        # ---------------------------------------------------------------
        # Timers
        # ---------------------------------------------------------------
        self.control_timer = self.create_timer(self.dt, self.control_loop)
        self.create_timer(0.1, self.publish_status)

        # Init timer
        self.init_timer = self.create_timer(0.1, self._check_init)
        self.init_start_time = self.get_clock().now()

        self.get_logger().info(
            f'Cartesian jog node starting — rate={self.control_rate}Hz | '
            f'max_lin={self.max_lin_vel}m/s | max_ang={self.max_ang_vel}rad/s')

    # -------------------------------------------------------------------
    # Initialization from encoders
    # -------------------------------------------------------------------
    def _make_fb_cb(self, joint_name):
        def callback(msg: Float64):
            self.current_joints[joint_name] = msg.data
            self._fb_received[joint_name] = True

            # Keep updating pose from real feedback when not jogging
            if self.initialized and not self.is_jogging:
                self._update_pose_from_joints()
        return callback

    def _check_init(self):
        if all(self._fb_received.values()):
            self._update_pose_from_joints()
            self.initialized = True
            self.init_timer.cancel()
            self.get_logger().info(
                f'✅ Jog initialized: '
                f'({self.current_pose["x"]:.3f}, '
                f'{self.current_pose["y"]:.3f}, '
                f'{self.current_pose["z"]:.3f})')
            return

        elapsed = (self.get_clock().now() - self.init_start_time).nanoseconds / 1e9
        if elapsed > self.feedback_timeout:
            missing = [k for k, v in self._fb_received.items() if not v]
            self.get_logger().warn(
                f'⚠️ Feedback timeout! Missing: {missing}. '
                f'Using zeros as fallback.')
            for k in self.current_joints:
                if self.current_joints[k] is None:
                    self.current_joints[k] = 0.0
            self._update_pose_from_joints()
            self.initialized = True
            self.init_timer.cancel()

    def _update_pose_from_joints(self):
        fk = self.kin.forward(
            self.current_joints['q1'],
            self.current_joints['q2'],
            self.current_joints['q3'],
            self.current_joints['q4'],
            self.current_joints.get('q5', 0.0))
        self.current_pose = {
            'x': fk['x'], 'y': fk['y'], 'z': fk['z'],
            'roll': fk['roll'], 'pitch': fk['pitch'],
        }

    # -------------------------------------------------------------------
    # Velocity command callback
    # -------------------------------------------------------------------
    def cb_cmd_vel(self, msg: Twist):
        self.cmd_vx = self._clamp(msg.linear.x, -self.max_lin_vel, self.max_lin_vel)
        self.cmd_vy = self._clamp(msg.linear.y, -self.max_lin_vel, self.max_lin_vel)
        self.cmd_vz = self._clamp(msg.linear.z, -self.max_lin_vel, self.max_lin_vel)
        self.cmd_vroll = self._clamp(msg.angular.x, -self.max_ang_vel, self.max_ang_vel)
        self.cmd_vpitch = self._clamp(msg.angular.y, -self.max_ang_vel, self.max_ang_vel)
        self.last_cmd_time = self.get_clock().now()

    # -------------------------------------------------------------------
    # Control loop — integrate velocity → position → IK → publish joints
    # -------------------------------------------------------------------
    def control_loop(self):
        if not self.initialized:
            return

        # Check velocity timeout — stop if no commands received recently
        elapsed = (self.get_clock().now() - self.last_cmd_time).nanoseconds / 1e9
        if elapsed > self.vel_timeout:
            if self.is_jogging:
                self.is_jogging = False
                # Re-sync pose from feedback
                self._update_pose_from_joints()
            return

        # Check if velocity is in deadzone
        total_vel = (abs(self.cmd_vx) + abs(self.cmd_vy) + abs(self.cmd_vz) +
                     abs(self.cmd_vroll) + abs(self.cmd_vpitch))
        if total_vel < self.deadzone:
            if self.is_jogging:
                self.is_jogging = False
                self._update_pose_from_joints()
            return

        self.is_jogging = True

        # Integrate: new_pos = current_pos + velocity * dt
        new_x = self.current_pose['x'] + self.cmd_vx * self.dt
        new_y = self.current_pose['y'] + self.cmd_vy * self.dt
        new_z = self.current_pose['z'] + self.cmd_vz * self.dt
        new_roll = self.current_pose['roll'] + self.cmd_vroll * self.dt
        new_pitch = self.current_pose['pitch'] + self.cmd_vpitch * self.dt

        # Clamp to workspace limits
        new_x = self._clamp(new_x, self.workspace['x_min'], self.workspace['x_max'])
        new_y = self._clamp(new_y, self.workspace['y_min'], self.workspace['y_max'])
        new_z = self._clamp(new_z, self.workspace['z_min'], self.workspace['z_max'])
        new_pitch = self._clamp(new_pitch, self.workspace['pitch_min'], self.workspace['pitch_max'])

        # Compute IK
        result = self.kin.inverse(new_x, new_y, new_z, new_roll, new_pitch)

        if result is None:
            # Unreachable — don't move, keep current position
            self.get_logger().debug(
                f'Jog target unreachable: ({new_x:.3f}, {new_y:.3f}, {new_z:.3f})')
            return

        # Publish joint angles
        for joint_name, pub in self.pub_joints.items():
            msg = Float64()
            msg.data = result[joint_name]
            pub.publish(msg)

        # Update current pose
        self.current_pose = {
            'x': new_x, 'y': new_y, 'z': new_z,
            'roll': new_roll, 'pitch': new_pitch,
        }
        self.current_joints.update(result)

    # -------------------------------------------------------------------
    # Status
    # -------------------------------------------------------------------
    def publish_status(self):
        msg = Bool()
        msg.data = self.is_jogging
        self.pub_is_jogging.publish(msg)

        if self.current_pose:
            pose = Pose()
            pose.position.x = self.current_pose['x']
            pose.position.y = self.current_pose['y']
            pose.position.z = self.current_pose['z']
            pose.orientation.x = self.current_pose['roll']
            pose.orientation.y = self.current_pose['pitch']
            self.pub_pose.publish(pose)

    # -------------------------------------------------------------------
    # Utility
    # -------------------------------------------------------------------
    @staticmethod
    def _clamp(value, min_val, max_val):
        return max(min_val, min(max_val, value))


def main(args=None):
    rclpy.init(args=args)
    node = CartesianJogNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()