"""
ROS2 Node: Arm Mode Manager

Manages switching between control modes:
  - JOG mode: velocity control via /cmd_vel/arm
      - cartesian: velocity in world-frame XYZ + roll/pitch (uses IK)
      - relative:  velocity rotated by q1 so X=forward, Y=lateral (uses IK)
  - TRAJECTORY mode: point-to-point cartesian via /arm_cartesian/target
  - IDLE mode: no movement

Only one mode is active at a time. When switching modes, the new mode
starts from the current position (read from encoder feedback).

Topics:
  /arm_mode/set (String)              → Set mode: "jog", "trajectory", "idle"
  /arm_mode/current (String)          → Current active mode
  /arm_jog/mode (String)              → Jog sub-mode: "cartesian", "relative"
  /arm_jog/mode/current (String)      → Current jog sub-mode
  /cmd_vel/arm (Twist)                → Jog velocity (only active in JOG mode)
      cartesian: linear.xyz → world XYZ vel, angular.xy → roll/pitch vel
      relative:  linear.x → forward (arm direction), linear.y → lateral,
                 linear.z → Z (world), angular.xy → roll/pitch vel
  /arm_cartesian/target (Pose)        → Trajectory target (only in TRAJECTORY mode)
  /arm_cartesian/go_home (Bool)       → Go to home (only in TRAJECTORY mode)
  /arm_cartesian/cancel (Bool)        → Cancel trajectory
  /arm_cartesian/current_pose (Pose)  → Current end-effector pose
  /arm_cartesian/is_executing (Bool)  → Trajectory executing flag
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Bool, String
from geometry_msgs.msg import Twist, Pose
import math
import threading


class ArmKinematics:
    def __init__(self, l1, l2, l3, l4):
        self.l1, self.l2, self.l3, self.l4 = l1, l2, l3, l4

    def inverse(self, x, y, z, roll, pitch):
        q1 = math.atan2(y, x)
        q5 = roll
        a = math.sqrt(x**2 + y**2) - self.l4 * math.cos(pitch)
        b = z - self.l4 * math.sin(pitch) - self.l1
        d = (a**2 + b**2 - self.l2**2 - self.l3**2) / (2 * self.l2 * self.l3)
        if abs(d) > 1.0:
            return None
        d = max(-1.0, min(1.0, d))
        q3 = -math.atan2(math.sqrt(1 - d**2), d)
        q2 = math.atan2(b, a) - math.atan2(
            self.l3 * math.sin(q3), self.l2 + self.l3 * math.cos(q3))
        q4 = pitch - q2 - q3
        return {
            'q1': math.degrees(q1), 'q2': math.degrees(q2),
            'q3': math.degrees(q3), 'q4': math.degrees(q4),
            'q5': math.degrees(q5),
        }

    def forward(self, q1_deg, q2_deg, q3_deg, q4_deg, q5_deg):
        q1 = math.radians(q1_deg)
        q2 = math.radians(q2_deg)
        q3 = math.radians(q3_deg)
        q4 = math.radians(q4_deg)
        pitch = q2 + q3 + q4
        r = (self.l2 * math.cos(q2) + self.l3 * math.cos(q2 + q3) +
             self.l4 * math.cos(pitch))
        x = r * math.cos(q1)
        y = r * math.sin(q1)
        z = (self.l1 + self.l2 * math.sin(q2) +
             self.l3 * math.sin(q2 + q3) + self.l4 * math.sin(pitch))
        return {'x': x, 'y': y, 'z': z, 'roll': q5_deg, 'pitch': pitch}


def lerp(a, b, t):
    return a + (b - a) * t


class ArmModeManager(Node):
    def __init__(self):
        super().__init__('arm_mode_manager')

        # ---------------------------------------------------------------
        # Parameters
        # ---------------------------------------------------------------
        self.declare_parameter('l1', 0.10)
        self.declare_parameter('l2', 0.43)
        self.declare_parameter('l3', 0.43)
        self.declare_parameter('l4', 0.213)

        # Jog parameters
        self.declare_parameter('jog_rate', 10.0)
        self.declare_parameter('max_linear_vel', 0.1)
        self.declare_parameter('max_angular_vel', 0.5)
        self.declare_parameter('deadzone', 0.001)
        self.declare_parameter('vel_timeout', 0.5)
        self.declare_parameter('default_jog_mode', 'cartesian')

        # Trajectory parameters
        self.declare_parameter('step_size', 0.005)
        self.declare_parameter('waypoint_rate', 10.0)
        self.declare_parameter('orientation_step', 0.05)

        # Home position (degrees)
        self.declare_parameter('home_q1', 0.0)
        self.declare_parameter('home_q2', 0.0)
        self.declare_parameter('home_q3', 0.0)
        self.declare_parameter('home_q4', 0.0)
        self.declare_parameter('home_q5', 0.0)

        # Workspace limits
        self.declare_parameter('x_min', -1.0)
        self.declare_parameter('x_max', 1.0)
        self.declare_parameter('y_min', -1.0)
        self.declare_parameter('y_max', 1.0)
        self.declare_parameter('z_min', 0.0)
        self.declare_parameter('z_max', 1.0)
        self.declare_parameter('pitch_min', -1.57)
        self.declare_parameter('pitch_max', 1.57)

        self.declare_parameter('feedback_timeout', 5.0)
        self.declare_parameter('default_mode', 'trajectory')

        # Read params
        l1 = self.get_parameter('l1').get_parameter_value().double_value
        l2 = self.get_parameter('l2').get_parameter_value().double_value
        l3 = self.get_parameter('l3').get_parameter_value().double_value
        l4 = self.get_parameter('l4').get_parameter_value().double_value

        self.jog_rate = self.get_parameter('jog_rate').get_parameter_value().double_value
        self.max_lin_vel = self.get_parameter('max_linear_vel').get_parameter_value().double_value
        self.max_ang_vel = self.get_parameter('max_angular_vel').get_parameter_value().double_value
        self.deadzone = self.get_parameter('deadzone').get_parameter_value().double_value
        self.vel_timeout = self.get_parameter('vel_timeout').get_parameter_value().double_value
        self.jog_mode = self.get_parameter('default_jog_mode').get_parameter_value().string_value

        self.step_size = self.get_parameter('step_size').get_parameter_value().double_value
        self.waypoint_rate = self.get_parameter('waypoint_rate').get_parameter_value().double_value
        self.orientation_step = self.get_parameter('orientation_step').get_parameter_value().double_value

        self.home_joints = {
            'q1': self.get_parameter('home_q1').get_parameter_value().double_value,
            'q2': self.get_parameter('home_q2').get_parameter_value().double_value,
            'q3': self.get_parameter('home_q3').get_parameter_value().double_value,
            'q4': self.get_parameter('home_q4').get_parameter_value().double_value,
            'q5': self.get_parameter('home_q5').get_parameter_value().double_value,
        }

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

        self.feedback_timeout = self.get_parameter('feedback_timeout').get_parameter_value().double_value
        default_mode = self.get_parameter('default_mode').get_parameter_value().string_value

        self.kin = ArmKinematics(l1, l2, l3, l4)
        self.jog_dt = 1.0 / self.jog_rate

        # ---------------------------------------------------------------
        # State
        # ---------------------------------------------------------------
        self.mode = default_mode   # "idle", "jog", "trajectory"
        self.initialized = False
        self._fb_received = {'q1': False, 'q2': False, 'q3': False, 'q4': False}

        self.current_joints = {'q1': None, 'q2': None, 'q3': None, 'q4': None, 'q5': 0.0}
        self.current_pose = None

        # Jog state
        self.cmd_vx = 0.0
        self.cmd_vy = 0.0
        self.cmd_vz = 0.0
        self.cmd_vroll = 0.0
        self.cmd_vpitch = 0.0
        self.last_cmd_time = self.get_clock().now()

        # Trajectory state
        self.trajectory = []
        self.traj_lock = threading.Lock()
        self.is_traj_executing = False

        # ---------------------------------------------------------------
        # Feedback subscribers
        # ---------------------------------------------------------------
        self.create_subscription(Float64, '/arm_feedback/joint1_deg', self._make_fb_cb('q1'), 10)
        self.create_subscription(Float64, '/arm_feedback/joint2_deg', self._make_fb_cb('q2'), 10)
        self.create_subscription(Float64, '/arm_feedback/joint3_deg', self._make_fb_cb('q3'), 10)
        self.create_subscription(Float64, '/arm_feedback/joint4_deg', self._make_fb_cb('q4'), 10)

        # ---------------------------------------------------------------
        # Command subscribers
        # ---------------------------------------------------------------
        self.create_subscription(String, '/arm_mode/set', self.cb_set_mode, 10)
        self.create_subscription(String, '/arm_jog/mode', self.cb_jog_mode, 10)
        self.create_subscription(Twist, '/cmd_vel/arm', self.cb_cmd_vel, 10)
        self.create_subscription(Pose, '/arm_cartesian/target', self.cb_target, 10)
        self.create_subscription(Bool, '/arm_cartesian/go_home', self.cb_go_home, 10)
        self.create_subscription(Bool, '/arm_cartesian/cancel', self.cb_cancel, 10)

        # ---------------------------------------------------------------
        # Joint publishers (to coordinator)
        # ---------------------------------------------------------------
        self.pub_joints = {
            'q1': self.create_publisher(Float64, '/arm_teleop/joint1', 10),
            'q2': self.create_publisher(Float64, '/arm_teleop/joint2', 10),
            'q3': self.create_publisher(Float64, '/arm_teleop/joint3', 10),
            'q4': self.create_publisher(Float64, '/arm_teleop/joint4', 10),
            'q5': self.create_publisher(Float64, '/arm_teleop/joint5', 10),
        }

        # Status publishers
        self.pub_mode = self.create_publisher(String, '/arm_mode/current', 10)
        self.pub_jog_mode = self.create_publisher(String, '/arm_jog/mode/current', 10)
        self.pub_pose = self.create_publisher(Pose, '/arm_cartesian/current_pose', 10)
        self.pub_is_executing = self.create_publisher(Bool, '/arm_cartesian/is_executing', 10)

        # ---------------------------------------------------------------
        # Timers
        # ---------------------------------------------------------------
        self.jog_timer = self.create_timer(self.jog_dt, self.jog_loop)
        self.traj_timer = self.create_timer(1.0 / self.waypoint_rate, self.trajectory_loop)
        self.create_timer(0.1, self.publish_status)

        # Init timer
        self.init_timer = self.create_timer(0.1, self._check_init)
        self.init_start_time = self.get_clock().now()

        self.get_logger().info(
            f'Arm mode manager starting — default mode: {default_mode}, '
            f'default jog mode: {self.jog_mode}')

    # ===================================================================
    # INITIALIZATION
    # ===================================================================
    def _make_fb_cb(self, joint_name):
        def callback(msg: Float64):
            self.current_joints[joint_name] = msg.data
            self._fb_received[joint_name] = True
            if self.initialized and self.mode == 'idle':
                self._update_pose_from_joints()
        return callback

    def _check_init(self):
        if all(self._fb_received.values()):
            self._update_pose_from_joints()
            self.initialized = True
            self.init_timer.cancel()
            self.get_logger().info(
                f'✅ Initialized from encoders: '
                f'q=({self.current_joints["q1"]:.1f}, {self.current_joints["q2"]:.1f}, '
                f'{self.current_joints["q3"]:.1f}, {self.current_joints["q4"]:.1f})° | '
                f'xyz=({self.current_pose["x"]:.3f}, {self.current_pose["y"]:.3f}, '
                f'{self.current_pose["z"]:.3f})')
            return

        elapsed = (self.get_clock().now() - self.init_start_time).nanoseconds / 1e9
        if elapsed > self.feedback_timeout:
            missing = [k for k, v in self._fb_received.items() if not v]
            self.get_logger().warn(f'⚠️ Timeout! Missing: {missing}. Using zeros.')
            for k in self.current_joints:
                if self.current_joints[k] is None:
                    self.current_joints[k] = 0.0
            self._update_pose_from_joints()
            self.initialized = True
            self.init_timer.cancel()

    def _update_pose_from_joints(self):
        fk = self.kin.forward(
            self.current_joints['q1'], self.current_joints['q2'],
            self.current_joints['q3'], self.current_joints['q4'],
            self.current_joints.get('q5', 0.0))
        self.current_pose = {
            'x': fk['x'], 'y': fk['y'], 'z': fk['z'],
            'roll': fk['roll'], 'pitch': fk['pitch'],
        }

    def _sync_pose_from_feedback(self):
        """Force-read current position from feedback."""
        self._update_pose_from_joints()
        self.get_logger().info(
            f'📍 Synced pose: ({self.current_pose["x"]:.3f}, '
            f'{self.current_pose["y"]:.3f}, {self.current_pose["z"]:.3f})')

    # ===================================================================
    # MODE SWITCHING
    # ===================================================================
    def cb_set_mode(self, msg: String):
        new_mode = msg.data.strip().lower()

        if new_mode not in ('jog', 'trajectory', 'idle'):
            self.get_logger().warn(f'Unknown mode: {new_mode}. Use: jog, trajectory, idle')
            return

        if not self.initialized:
            self.get_logger().warn('Not initialized yet.')
            return

        if new_mode == self.mode:
            self.get_logger().info(f'Already in {new_mode} mode.')
            return

        old_mode = self.mode

        # --- Clean up old mode ---
        if old_mode == 'jog':
            self.cmd_vx = self.cmd_vy = self.cmd_vz = 0.0
            self.cmd_vroll = self.cmd_vpitch = 0.0

        elif old_mode == 'trajectory':
            with self.traj_lock:
                self.trajectory = []
                self.is_traj_executing = False

        # --- Sync position from encoders before entering new mode ---
        self._sync_pose_from_feedback()

        self.mode = new_mode
        self.get_logger().info(f'🔄 Mode: {old_mode} → {new_mode}')

    def cb_jog_mode(self, msg: String):
        """Switch jog sub-mode between cartesian and relative."""
        mode = msg.data.strip().lower()
        if mode not in ('cartesian', 'relative'):
            self.get_logger().warn(f'Unknown jog mode: {mode}. Use: cartesian, relative')
            return
        if mode == self.jog_mode:
            self.get_logger().info(f'Already in jog mode: {mode}')
            return
        # Sync pose before switching jog sub-mode
        if self.initialized:
            self._sync_pose_from_feedback()
        self.jog_mode = mode
        self.get_logger().info(f'🔀 Jog mode: {self.jog_mode}')

    # ===================================================================
    # JOG MODE
    # ===================================================================
    def cb_cmd_vel(self, msg: Twist):
        if self.mode != 'jog':
            return
        self.cmd_vx = self._clamp(msg.linear.x, -self.max_lin_vel, self.max_lin_vel)
        self.cmd_vy = self._clamp(msg.linear.y, -self.max_lin_vel, self.max_lin_vel)
        self.cmd_vz = self._clamp(msg.linear.z, -self.max_lin_vel, self.max_lin_vel)
        self.cmd_vroll = self._clamp(msg.angular.x, -self.max_ang_vel, self.max_ang_vel)
        self.cmd_vpitch = self._clamp(msg.angular.y, -self.max_ang_vel, self.max_ang_vel)
        self.last_cmd_time = self.get_clock().now()

    def jog_loop(self):
        if self.mode != 'jog' or not self.initialized:
            return

        # Timeout check
        elapsed = (self.get_clock().now() - self.last_cmd_time).nanoseconds / 1e9
        if elapsed > self.vel_timeout:
            return

        # Deadzone check
        total = (abs(self.cmd_vx) + abs(self.cmd_vy) + abs(self.cmd_vz) +
                 abs(self.cmd_vroll) + abs(self.cmd_vpitch))
        if total < self.deadzone:
            return

        if self.jog_mode == 'relative':
            self._jog_relative()
        else:
            self._jog_cartesian()

    def _jog_cartesian(self):
        """Jog in world-frame cartesian space — velocity in XYZ/roll/pitch, solved via IK."""
        new_x = self.current_pose['x'] + self.cmd_vx * self.jog_dt
        new_y = self.current_pose['y'] + self.cmd_vy * self.jog_dt
        new_z = self.current_pose['z'] + self.cmd_vz * self.jog_dt
        new_roll = self.current_pose['roll'] + self.cmd_vroll * self.jog_dt
        new_pitch = self.current_pose['pitch'] + self.cmd_vpitch * self.jog_dt

        # Clamp workspace
        new_x = self._clamp(new_x, self.workspace['x_min'], self.workspace['x_max'])
        new_y = self._clamp(new_y, self.workspace['y_min'], self.workspace['y_max'])
        new_z = self._clamp(new_z, self.workspace['z_min'], self.workspace['z_max'])
        new_pitch = self._clamp(new_pitch, self.workspace['pitch_min'], self.workspace['pitch_max'])

        result = self.kin.inverse(new_x, new_y, new_z, new_roll, new_pitch)
        if result is None:
            return

        self._publish_joints(result)
        self.current_pose = {
            'x': new_x, 'y': new_y, 'z': new_z,
            'roll': new_roll, 'pitch': new_pitch,
        }
        self.current_joints.update(result)

    def _jog_relative(self):
        """Jog relative to arm orientation — velocities rotated by q1.
        linear.x  → forward  (along arm direction in XY plane)
        linear.y  → lateral  (perpendicular to arm direction)
        linear.z  → Z world  (unchanged)
        angular.x → roll
        angular.y → pitch
        """
        q1_rad = math.radians(self.current_joints['q1'])
        cos_q1 = math.cos(q1_rad)
        sin_q1 = math.sin(q1_rad)

        # Rotate local XY velocity into world frame
        world_vx = self.cmd_vx * cos_q1 - self.cmd_vy * sin_q1
        world_vy = self.cmd_vx * sin_q1 + self.cmd_vy * cos_q1

        new_x = self.current_pose['x'] + world_vx * self.jog_dt
        new_y = self.current_pose['y'] + world_vy * self.jog_dt
        new_z = self.current_pose['z'] + self.cmd_vz * self.jog_dt
        new_roll = self.current_pose['roll'] + self.cmd_vroll * self.jog_dt
        new_pitch = self.current_pose['pitch'] + self.cmd_vpitch * self.jog_dt

        # Clamp workspace
        new_x = self._clamp(new_x, self.workspace['x_min'], self.workspace['x_max'])
        new_y = self._clamp(new_y, self.workspace['y_min'], self.workspace['y_max'])
        new_z = self._clamp(new_z, self.workspace['z_min'], self.workspace['z_max'])
        new_pitch = self._clamp(new_pitch, self.workspace['pitch_min'], self.workspace['pitch_max'])

        result = self.kin.inverse(new_x, new_y, new_z, new_roll, new_pitch)
        if result is None:
            return

        self._publish_joints(result)
        self.current_pose = {
            'x': new_x, 'y': new_y, 'z': new_z,
            'roll': new_roll, 'pitch': new_pitch,
        }
        self.current_joints.update(result)

    # ===================================================================
    # TRAJECTORY MODE (always cartesian)
    # ===================================================================
    def cb_target(self, msg: Pose):
        if self.mode != 'trajectory':
            self.get_logger().warn('Not in trajectory mode. Set mode first: "trajectory"')
            return
        if not self.initialized:
            return

        waypoints = self._generate_trajectory(
            self.current_pose['x'], self.current_pose['y'], self.current_pose['z'],
            self.current_pose['roll'], self.current_pose['pitch'],
            msg.position.x, msg.position.y, msg.position.z,
            msg.orientation.x, msg.orientation.y)

        if not waypoints:
            self.get_logger().info('Target same as current — skipping.')
            return

        # Validate all waypoints
        for i, (wx, wy, wz, wr, wp) in enumerate(waypoints):
            if self.kin.inverse(wx, wy, wz, wr, wp) is None:
                self.get_logger().warn(f'Waypoint {i} unreachable. Rejected.')
                return

        with self.traj_lock:
            self.trajectory = waypoints
            self.is_traj_executing = True

        self.get_logger().info(
            f'Trajectory: {len(waypoints)} pts → '
            f'({msg.position.x:.3f}, {msg.position.y:.3f}, {msg.position.z:.3f})')

    def cb_go_home(self, msg: Bool):
        if not msg.data or self.mode != 'trajectory':
            return
        home_fk = self.kin.forward(
            self.home_joints['q1'], self.home_joints['q2'],
            self.home_joints['q3'], self.home_joints['q4'],
            self.home_joints['q5'])
        target = Pose()
        target.position.x = home_fk['x']
        target.position.y = home_fk['y']
        target.position.z = home_fk['z']
        target.orientation.x = math.radians(home_fk['roll'])
        target.orientation.y = home_fk['pitch']
        self.get_logger().info('🏠 Going home...')
        self.cb_target(target)

    def cb_cancel(self, msg: Bool):
        if msg.data:
            with self.traj_lock:
                self.trajectory = []
                self.is_traj_executing = False
            self.get_logger().info('Trajectory cancelled.')

    def trajectory_loop(self):
        if self.mode != 'trajectory' or not self.initialized:
            return

        with self.traj_lock:
            if not self.trajectory:
                if self.is_traj_executing:
                    self.is_traj_executing = False
                    self.get_logger().info('✅ Trajectory complete.')
                return
            wx, wy, wz, wr, wp = self.trajectory.pop(0)

        result = self.kin.inverse(wx, wy, wz, wr, wp)
        if result is None:
            self.get_logger().warn('Waypoint unreachable. Stopping.')
            with self.traj_lock:
                self.trajectory = []
                self.is_traj_executing = False
            return

        self._publish_joints(result)
        self.current_pose = {'x': wx, 'y': wy, 'z': wz, 'roll': wr, 'pitch': wp}
        self.current_joints.update(result)

    def _generate_trajectory(self, sx, sy, sz, sr, sp, ex, ey, ez, er, ep):
        dx, dy, dz = ex - sx, ey - sy, ez - sz
        dist = math.sqrt(dx**2 + dy**2 + dz**2)

        if dist < 1e-6:
            max_orient = max(abs(er - sr), abs(ep - sp))
            if max_orient < 1e-6:
                return []
            n = max(2, int(math.ceil(max_orient / self.orientation_step)))
        else:
            n = max(2, int(math.ceil(dist / self.step_size)))

        return [(lerp(sx, ex, i/n), lerp(sy, ey, i/n), lerp(sz, ez, i/n),
                 lerp(sr, er, i/n), lerp(sp, ep, i/n)) for i in range(1, n + 1)]

    # ===================================================================
    # COMMON
    # ===================================================================
    def _publish_joints(self, ik_result):
        for name, pub in self.pub_joints.items():
            msg = Float64()
            msg.data = ik_result[name]
            pub.publish(msg)

    def publish_status(self):
        # Mode
        mode_msg = String()
        mode_msg.data = self.mode
        self.pub_mode.publish(mode_msg)

        # Jog sub-mode
        jog_mode_msg = String()
        jog_mode_msg.data = self.jog_mode
        self.pub_jog_mode.publish(jog_mode_msg)

        # Executing
        exec_msg = Bool()
        exec_msg.data = self.is_traj_executing
        self.pub_is_executing.publish(exec_msg)

        # Pose
        if self.current_pose:
            pose = Pose()
            pose.position.x = self.current_pose['x']
            pose.position.y = self.current_pose['y']
            pose.position.z = self.current_pose['z']
            pose.orientation.x = self.current_pose['roll']
            pose.orientation.y = self.current_pose['pitch']
            self.pub_pose.publish(pose)

    @staticmethod
    def _clamp(val, lo, hi):
        return max(lo, min(hi, val))


def main(args=None):
    rclpy.init(args=args)
    node = ArmModeManager()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()