import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, Bool
from geometry_msgs.msg import Pose
import math
import threading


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


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


class CartesianInterpolatorNode(Node):
    def __init__(self):
        super().__init__('cartesian_interpolator')

        # ---------------------------------------------------------------
        # Parameters
        # ---------------------------------------------------------------
        # Arm link lengths (meters) — UPDATE THESE
        self.declare_parameter('l1', 0.10)
        self.declare_parameter('l2', 0.30)
        self.declare_parameter('l3', 0.30)
        self.declare_parameter('l4', 0.15)

        # Interpolation
        self.declare_parameter('step_size', 0.01)        # meters between waypoints
        self.declare_parameter('waypoint_rate', 20.0)     # Hz
        self.declare_parameter('orientation_step', 0.05)  # radians max per waypoint

        # Home position (degrees)
        self.declare_parameter('home_q1', 0.0)
        self.declare_parameter('home_q2', 0.0)
        self.declare_parameter('home_q3', 0.0)
        self.declare_parameter('home_q4', 0.0)
        self.declare_parameter('home_q5', 0.0)

        # Enable/disable target_direct
        self.declare_parameter('enable_direct_mode', True)

        # Init timeout
        self.declare_parameter('feedback_timeout', 5.0)   # seconds to wait for encoders

        l1 = self.get_parameter('l1').get_parameter_value().double_value
        l2 = self.get_parameter('l2').get_parameter_value().double_value
        l3 = self.get_parameter('l3').get_parameter_value().double_value
        l4 = self.get_parameter('l4').get_parameter_value().double_value
        self.step_size = self.get_parameter('step_size').get_parameter_value().double_value
        self.waypoint_rate = self.get_parameter('waypoint_rate').get_parameter_value().double_value
        self.orientation_step = self.get_parameter('orientation_step').get_parameter_value().double_value
        self.enable_direct = self.get_parameter('enable_direct_mode').get_parameter_value().bool_value
        self.feedback_timeout = self.get_parameter('feedback_timeout').get_parameter_value().double_value

        self.home_joints = {
            'q1': self.get_parameter('home_q1').get_parameter_value().double_value,
            'q2': self.get_parameter('home_q2').get_parameter_value().double_value,
            'q3': self.get_parameter('home_q3').get_parameter_value().double_value,
            'q4': self.get_parameter('home_q4').get_parameter_value().double_value,
            'q5': self.get_parameter('home_q5').get_parameter_value().double_value,
        }

        self.kin = ArmKinematics(l1, l2, l3, l4)

        # ---------------------------------------------------------------
        # State: will be initialized from encoder feedback
        # ---------------------------------------------------------------
        self.current_joints = {'q1': None, 'q2': None, 'q3': None, 'q4': None, 'q5': 0.0}
        self.current_pose = None
        self.initialized = False

        # Feedback received flags
        self._fb_received = {'q1': False, 'q2': False, 'q3': False, 'q4': False}

        # Trajectory
        self.trajectory = []
        self.traj_lock = threading.Lock()
        self.is_executing = False

        # ---------------------------------------------------------------
        # Feedback subscribers (read actual joint positions in degrees)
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
        # Command subscribers
        # ---------------------------------------------------------------
        self.create_subscription(
            Pose, '/arm_cartesian/target', self.cb_target, 10)
        self.create_subscription(
            Bool, '/arm_cartesian/cancel', self.cb_cancel, 10)
        self.create_subscription(
            Bool, '/arm_cartesian/go_home', self.cb_go_home, 10)

        if self.enable_direct:
            self.create_subscription(
                Pose, '/arm_cartesian/target_direct', self.cb_target_direct, 10)

        # ---------------------------------------------------------------
        # Joint publishers (to coordinator)
        # ---------------------------------------------------------------
        self.pub_joints = {
            'q1': self.create_publisher(Float64, '/arm_teleop/joint1_raw', 10),
            'q2': self.create_publisher(Float64, '/arm_teleop/joint2_raw', 10),
            'q3': self.create_publisher(Float64, '/arm_teleop/joint3_raw', 10),
            'q4': self.create_publisher(Float64, '/arm_teleop/joint4_raw', 10),
        }

        # Cartesian pose feedback
        self.pub_current_pose = self.create_publisher(
            Pose, '/arm_cartesian/current_pose', 10)
        self.pub_is_executing = self.create_publisher(
            Bool, '/arm_cartesian/is_executing', 10)

        # ---------------------------------------------------------------
        # Timers
        # ---------------------------------------------------------------
        self.exec_timer = self.create_timer(
            1.0 / self.waypoint_rate, self.execute_waypoint)
        self.create_timer(0.1, self.publish_status)

        # Initialization timer — wait for feedback
        self.init_timer = self.create_timer(0.1, self._check_init)
        self.init_start_time = self.get_clock().now()

        self.get_logger().info(
            f'Cartesian interpolator starting — waiting for encoder feedback...')

    # -------------------------------------------------------------------
    # Initialization from encoder feedback
    # -------------------------------------------------------------------
    def _make_fb_cb(self, joint_name):
        def callback(msg: Float64):
            self.current_joints[joint_name] = msg.data
            self._fb_received[joint_name] = True

            # Keep updating current pose from real feedback
            if self.initialized and not self.is_executing:
                self._update_pose_from_joints()
        return callback

    def _check_init(self):
        """Wait until we have feedback from all 4 joints."""
        all_received = all(self._fb_received.values())

        if all_received:
            self._update_pose_from_joints()
            self.initialized = True
            self.init_timer.cancel()

            self.get_logger().info(
                f'✅ Initialized from encoders: '
                f'q1={self.current_joints["q1"]:.1f}° '
                f'q2={self.current_joints["q2"]:.1f}° '
                f'q3={self.current_joints["q3"]:.1f}° '
                f'q4={self.current_joints["q4"]:.1f}°')

            if self.current_pose:
                self.get_logger().info(
                    f'   Cartesian: ({self.current_pose["x"]:.3f}, '
                    f'{self.current_pose["y"]:.3f}, '
                    f'{self.current_pose["z"]:.3f})')
            return

        # Check timeout
        elapsed = (self.get_clock().now() - self.init_start_time).nanoseconds / 1e9
        if elapsed > self.feedback_timeout:
            missing = [k for k, v in self._fb_received.items() if not v]
            self.get_logger().warn(
                f'⚠️ Feedback timeout! Missing: {missing}. '
                f'Using home position as fallback.')

            # Use home position as fallback
            for k, v in self.home_joints.items():
                if self.current_joints[k] is None:
                    self.current_joints[k] = v

            self._update_pose_from_joints()
            self.initialized = True
            self.init_timer.cancel()

    def _update_pose_from_joints(self):
        """Compute Cartesian pose from current joint angles."""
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
    # Trajectory generation
    # -------------------------------------------------------------------
    def generate_linear_trajectory(
        self,
        start_x, start_y, start_z, start_roll, start_pitch,
        end_x, end_y, end_z, end_roll, end_pitch
    ) -> list:
        dx = end_x - start_x
        dy = end_y - start_y
        dz = end_z - start_z
        distance = math.sqrt(dx**2 + dy**2 + dz**2)

        if distance < 1e-6:
            d_roll = abs(end_roll - start_roll)
            d_pitch = abs(end_pitch - start_pitch)
            max_orient_change = max(d_roll, d_pitch)
            if max_orient_change < 1e-6:
                return []
            num_steps = max(2, int(math.ceil(max_orient_change / self.orientation_step)))
        else:
            num_steps = max(2, int(math.ceil(distance / self.step_size)))

        waypoints = []
        for i in range(1, num_steps + 1):
            t = i / num_steps
            wx = lerp(start_x, end_x, t)
            wy = lerp(start_y, end_y, t)
            wz = lerp(start_z, end_z, t)
            wr = lerp(start_roll, end_roll, t)
            wp = lerp(start_pitch, end_pitch, t)
            waypoints.append((wx, wy, wz, wr, wp))

        return waypoints

    # -------------------------------------------------------------------
    # Command callbacks
    # -------------------------------------------------------------------
    def cb_target(self, msg: Pose):
        if not self.initialized:
            self.get_logger().warn('Not initialized yet — ignoring target.')
            return

        target_x = msg.position.x
        target_y = msg.position.y
        target_z = msg.position.z
        target_roll = msg.orientation.x
        target_pitch = msg.orientation.y

        waypoints = self.generate_linear_trajectory(
            self.current_pose['x'], self.current_pose['y'], self.current_pose['z'],
            self.current_pose['roll'], self.current_pose['pitch'],
            target_x, target_y, target_z, target_roll, target_pitch)

        if not waypoints:
            self.get_logger().info('Target same as current — skipping.')
            return

        # Validate all waypoints
        for i, (wx, wy, wz, wr, wp) in enumerate(waypoints):
            if self.kin.inverse(wx, wy, wz, wr, wp) is None:
                self.get_logger().warn(
                    f'Waypoint {i}/{len(waypoints)} unreachable: '
                    f'({wx:.3f}, {wy:.3f}, {wz:.3f}). Rejected.')
                return

        with self.traj_lock:
            self.trajectory = waypoints
            self.is_executing = True

        self.get_logger().info(
            f'Trajectory: {len(waypoints)} pts | '
            f'({self.current_pose["x"]:.3f},{self.current_pose["y"]:.3f},'
            f'{self.current_pose["z"]:.3f}) → '
            f'({target_x:.3f},{target_y:.3f},{target_z:.3f})')

    def cb_target_direct(self, msg: Pose):
        """Send directly to IK without interpolation (optional)."""
        if not self.initialized:
            self.get_logger().warn('Not initialized — ignoring direct target.')
            return

        result = self.kin.inverse(
            msg.position.x, msg.position.y, msg.position.z,
            msg.orientation.x, msg.orientation.y)

        if result is None:
            self.get_logger().warn('Direct target unreachable.')
            return

        with self.traj_lock:
            self.trajectory = []
            self.is_executing = False

        self._publish_joints(result)
        self._update_current_pose(
            msg.position.x, msg.position.y, msg.position.z,
            msg.orientation.x, msg.orientation.y, result)

    def cb_go_home(self, msg: Bool):
        """Move to home position via Cartesian interpolation."""
        if not msg.data:
            return
        if not self.initialized:
            self.get_logger().warn('Not initialized — cannot go home.')
            return

        # Compute home Cartesian pose
        home_fk = self.kin.forward(
            self.home_joints['q1'], self.home_joints['q2'],
            self.home_joints['q3'], self.home_joints['q4'],
            self.home_joints['q5'])

        # Create a Pose msg and send through the normal target pipeline
        target = Pose()
        target.position.x = home_fk['x']
        target.position.y = home_fk['y']
        target.position.z = home_fk['z']
        target.orientation.x = math.radians(home_fk['roll'])
        target.orientation.y = home_fk['pitch']

        self.get_logger().info(
            f'Going home → ({home_fk["x"]:.3f}, {home_fk["y"]:.3f}, {home_fk["z"]:.3f})')
        self.cb_target(target)

    def cb_cancel(self, msg: Bool):
        if msg.data:
            with self.traj_lock:
                self.trajectory = []
                self.is_executing = False
            self.get_logger().info('Trajectory cancelled.')

    # -------------------------------------------------------------------
    # Waypoint execution
    # -------------------------------------------------------------------
    def execute_waypoint(self):
        with self.traj_lock:
            if not self.trajectory:
                if self.is_executing:
                    self.is_executing = False
                    self.get_logger().info('✅ Trajectory complete.')
                return
            wx, wy, wz, wr, wp = self.trajectory.pop(0)
            remaining = len(self.trajectory)

        result = self.kin.inverse(wx, wy, wz, wr, wp)
        if result is None:
            self.get_logger().warn(f'Waypoint unreachable during exec. Stopping.')
            with self.traj_lock:
                self.trajectory = []
                self.is_executing = False
            return

        self._publish_joints(result)
        self._update_current_pose(wx, wy, wz, wr, wp, result)

        if remaining % 10 == 0 and remaining > 0:
            self.get_logger().debug(f'Waypoint ({wx:.3f},{wy:.3f},{wz:.3f}) | {remaining} left')

    # -------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------
    def _publish_joints(self, ik_result: dict):
        for joint_name, pub in self.pub_joints.items():
            msg = Float64()
            msg.data = ik_result[joint_name]
            pub.publish(msg)

    def _update_current_pose(self, x, y, z, roll, pitch, joints):
        self.current_pose = {'x': x, 'y': y, 'z': z, 'roll': roll, 'pitch': pitch}
        self.current_joints.update(joints)

    def publish_status(self):
        # Executing flag
        msg = Bool()
        msg.data = self.is_executing
        self.pub_is_executing.publish(msg)

        # Current Cartesian pose
        if self.current_pose:
            pose = Pose()
            pose.position.x = self.current_pose['x']
            pose.position.y = self.current_pose['y']
            pose.position.z = self.current_pose['z']
            pose.orientation.x = self.current_pose['roll']
            pose.orientation.y = self.current_pose['pitch']
            self.pub_current_pose.publish(pose)


def main(args=None):
    rclpy.init(args=args)
    node = CartesianInterpolatorNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()