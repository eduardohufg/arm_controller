"""
ROS2 Arm Simulator — 5-DOF 3D Visualization (Position Control)

Directly receives joint angles from arm_mode_manager and applies them,
publishing encoder feedback back. No velocity profiles or coordinator needed.

Loop:
  arm_mode_manager  →  /arm_teleop/joint1-4_raw, joint5  →  this node
  this node          →  /arm_feedback/joint1-4_deg        →  arm_mode_manager

Run:
  ros2 run <your_pkg> arm_simulator
  python3 arm_simulator.py
"""

import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64, String, Bool
from geometry_msgs.msg import Pose
import math
import threading
import numpy as np

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.widgets import Button
import matplotlib.gridspec as gridspec


# ======================================================================
# Forward Kinematics
# ======================================================================
class ArmFK:
    def __init__(self, l1=0.10, l2=0.43, l3=0.43, l4=0.213):
        self.l1, self.l2, self.l3, self.l4 = l1, l2, l3, l4

    def joint_positions(self, q1_deg, q2_deg, q3_deg, q4_deg):
        q1 = math.radians(q1_deg)
        q2 = math.radians(q2_deg)
        q3 = math.radians(q3_deg)
        q4 = math.radians(q4_deg)

        positions = [(0.0, 0.0, 0.0)]
        positions.append((0.0, 0.0, self.l1))

        x2 = self.l2 * math.cos(q2) * math.cos(q1)
        y2 = self.l2 * math.cos(q2) * math.sin(q1)
        z2 = self.l1 + self.l2 * math.sin(q2)
        positions.append((x2, y2, z2))

        q23 = q2 + q3
        x3 = (self.l2 * math.cos(q2) + self.l3 * math.cos(q23)) * math.cos(q1)
        y3 = (self.l2 * math.cos(q2) + self.l3 * math.cos(q23)) * math.sin(q1)
        z3 = self.l1 + self.l2 * math.sin(q2) + self.l3 * math.sin(q23)
        positions.append((x3, y3, z3))

        q234 = q2 + q3 + q4
        r = (self.l2 * math.cos(q2) + self.l3 * math.cos(q23) +
             self.l4 * math.cos(q234))
        x4 = r * math.cos(q1)
        y4 = r * math.sin(q1)
        z4 = (self.l1 + self.l2 * math.sin(q2) +
              self.l3 * math.sin(q23) + self.l4 * math.sin(q234))
        positions.append((x4, y4, z4))

        return positions

    def end_effector(self, q1_deg, q2_deg, q3_deg, q4_deg, q5_deg=0.0):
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
        return x, y, z, q5_deg, math.degrees(pitch)


# ======================================================================
# ROS2 Simulator Node
# ======================================================================
class ArmSimulator(Node):
    def __init__(self):
        super().__init__('arm_simulator')

        self.declare_parameter('rate', 50.0)
        self.declare_parameter('l1', 0.10)
        self.declare_parameter('l2', 0.43)
        self.declare_parameter('l3', 0.43)
        self.declare_parameter('l4', 0.213)

        rate = self.get_parameter('rate').get_parameter_value().double_value
        l1 = self.get_parameter('l1').get_parameter_value().double_value
        l2 = self.get_parameter('l2').get_parameter_value().double_value
        l3 = self.get_parameter('l3').get_parameter_value().double_value
        l4 = self.get_parameter('l4').get_parameter_value().double_value

        self.fk = ArmFK(l1, l2, l3, l4)
        self.dt = 1.0 / rate

        # Joint state — direct position
        self.joints = {'q1': 0.0, 'q2': 0.0, 'q3': 0.0, 'q4': 0.0, 'q5': 0.0}

        # Status from arm_mode_manager
        self.arm_mode = 'idle'
        self.jog_mode = 'cartesian'
        self.is_executing = False
        self.manager_pose = {'x': 0, 'y': 0, 'z': 0, 'roll': 0, 'pitch': 0}

        # Trail
        self.trail_x, self.trail_y, self.trail_z = [], [], []
        self.max_trail = 500

        self.lock = threading.Lock()

        # --- Subscribers: raw angles from arm_mode_manager ---
        self.create_subscription(Float64, '/arm_teleop/joint1_raw', self._make_joint_cb('q1'), 10)
        self.create_subscription(Float64, '/arm_teleop/joint2_raw', self._make_joint_cb('q2'), 10)
        self.create_subscription(Float64, '/arm_teleop/joint3_raw', self._make_joint_cb('q3'), 10)
        self.create_subscription(Float64, '/arm_teleop/joint4_raw', self._make_joint_cb('q4'), 10)
        self.create_subscription(Float64, '/arm_teleop/joint5', self._make_joint_cb('q5'), 10)

        # Status
        self.create_subscription(String, '/arm_mode/current', self._cb_mode, 10)
        self.create_subscription(String, '/arm_jog/mode/current', self._cb_jog_mode, 10)
        self.create_subscription(Bool, '/arm_cartesian/is_executing', self._cb_exec, 10)
        self.create_subscription(Pose, '/arm_cartesian/current_pose', self._cb_pose, 10)

        # --- Publishers: encoder feedback ---
        self.pub_fb = {
            'q1': self.create_publisher(Float64, '/arm_feedback/joint1_deg', 10),
            'q2': self.create_publisher(Float64, '/arm_feedback/joint2_deg', 10),
            'q3': self.create_publisher(Float64, '/arm_feedback/joint3_deg', 10),
            'q4': self.create_publisher(Float64, '/arm_feedback/joint4_deg', 10),
        }

        self.create_timer(self.dt, self.sim_step)
        self.get_logger().info(f'Arm simulator ready | rate={rate}Hz | position control')

    def _make_joint_cb(self, name):
        def cb(msg: Float64):
            with self.lock:
                self.joints[name] = msg.data
        return cb

    def _cb_mode(self, msg: String):
        self.arm_mode = msg.data

    def _cb_jog_mode(self, msg: String):
        self.jog_mode = msg.data

    def _cb_exec(self, msg: Bool):
        self.is_executing = msg.data

    def _cb_pose(self, msg: Pose):
        self.manager_pose = {
            'x': msg.position.x, 'y': msg.position.y, 'z': msg.position.z,
            'roll': msg.orientation.x, 'pitch': msg.orientation.y,
        }

    def sim_step(self):
        with self.lock:
            for name in ('q1', 'q2', 'q3', 'q4'):
                msg = Float64()
                msg.data = self.joints[name]
                self.pub_fb[name].publish(msg)

            ee = self.fk.end_effector(
                self.joints['q1'], self.joints['q2'],
                self.joints['q3'], self.joints['q4'], self.joints['q5'])
            self.trail_x.append(ee[0])
            self.trail_y.append(ee[1])
            self.trail_z.append(ee[2])
            if len(self.trail_x) > self.max_trail:
                self.trail_x.pop(0)
                self.trail_y.pop(0)
                self.trail_z.pop(0)

    def get_state(self):
        with self.lock:
            joints = dict(self.joints)
            positions = self.fk.joint_positions(
                joints['q1'], joints['q2'], joints['q3'], joints['q4'])
            ee = self.fk.end_effector(
                joints['q1'], joints['q2'], joints['q3'], joints['q4'], joints['q5'])
            trail = (list(self.trail_x), list(self.trail_y), list(self.trail_z))
        return joints, positions, ee, trail


# ======================================================================
# Visualization
# ======================================================================
class ArmVisualizer:
    C_BG = '#1a1a2e'
    C_GRID = '#2a2a4a'
    C_LINK = ['#00d4ff', '#00b4d8', '#0096c7', '#0077b6']
    C_JOINT = '#ff6b6b'
    C_EE = '#ffd93d'
    C_TRAIL = '#6c5ce7'
    C_TEXT = '#e0e0e0'
    C_ACCENT = '#00d4ff'

    def __init__(self, node: ArmSimulator):
        self.node = node

        self.fig = plt.figure(figsize=(16, 9), facecolor=self.C_BG)
        self.fig.canvas.manager.set_window_title('Arm Simulator — 5-DOF')

        gs = gridspec.GridSpec(3, 4, figure=self.fig,
                               hspace=0.3, wspace=0.3,
                               left=0.05, right=0.95, top=0.93, bottom=0.08)

        self.ax3d = self.fig.add_subplot(gs[:, :3], projection='3d', facecolor=self.C_BG)
        self.ax_joints = self.fig.add_subplot(gs[0, 3], facecolor=self.C_BG)
        self.ax_pose = self.fig.add_subplot(gs[1, 3], facecolor=self.C_BG)
        self.ax_status = self.fig.add_subplot(gs[2, 3], facecolor=self.C_BG)

        for ax in [self.ax_joints, self.ax_pose, self.ax_status]:
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_color(self.C_GRID)

        self.fig.suptitle('ARM SIMULATOR', fontsize=14, fontweight='bold',
                          color=self.C_ACCENT, fontfamily='monospace', y=0.97)

        ax_btn = self.fig.add_axes([0.05, 0.01, 0.1, 0.04])
        self.btn_clear = Button(ax_btn, 'Clear Trail', color='#2a2a4a', hovercolor='#3a3a5a')
        self.btn_clear.label.set_color(self.C_TEXT)
        self.btn_clear.label.set_fontsize(9)
        self.btn_clear.on_clicked(self._clear_trail)

        self.ws_lim = 0.8

    def _setup_3d(self):
        ax = self.ax3d
        ax.set_xlim(-self.ws_lim, self.ws_lim)
        ax.set_ylim(-self.ws_lim, self.ws_lim)
        ax.set_zlim(-0.1, self.ws_lim + 0.2)
        ax.set_xlabel('X', color=self.C_TEXT, fontsize=8, labelpad=2)
        ax.set_ylabel('Y', color=self.C_TEXT, fontsize=8, labelpad=2)
        ax.set_zlabel('Z', color=self.C_TEXT, fontsize=8, labelpad=2)
        ax.tick_params(colors=self.C_TEXT, labelsize=7)
        for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
            pane.set_facecolor(self.C_BG)
            pane.set_edgecolor(self.C_GRID)
        ax.grid(True, alpha=0.15, color=self.C_GRID)

    def _clear_trail(self, event=None):
        with self.node.lock:
            self.node.trail_x.clear()
            self.node.trail_y.clear()
            self.node.trail_z.clear()

    def _draw_panel(self, ax):
        ax.cla()
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(self.C_GRID)

    def update(self, frame):
        joints, positions, ee, trail = self.node.get_state()

        # === 3D ===
        self.ax3d.cla()
        self._setup_3d()

        xs = [p[0] for p in positions]
        ys = [p[1] for p in positions]
        zs = [p[2] for p in positions]

        for i in range(len(positions) - 1):
            self.ax3d.plot(
                [xs[i], xs[i+1]], [ys[i], ys[i+1]], [zs[i], zs[i+1]],
                color=self.C_LINK[min(i, 3)], linewidth=4, solid_capstyle='round')

        self.ax3d.scatter(xs[:-1], ys[:-1], zs[:-1],
                          color=self.C_JOINT, s=60, zorder=5,
                          edgecolors='white', linewidths=0.5)

        self.ax3d.scatter([xs[-1]], [ys[-1]], [zs[-1]],
                          color=self.C_EE, s=100, zorder=6,
                          marker='D', edgecolors='white', linewidths=0.8)

        q1_rad = math.radians(joints['q1'])
        self.ax3d.quiver(xs[-1], ys[-1], zs[-1],
                         0.08 * math.cos(q1_rad), 0.08 * math.sin(q1_rad), 0,
                         color=self.C_EE, arrow_length_ratio=0.3, linewidth=1.5)

        t = np.linspace(0, 2 * np.pi, 32)
        self.ax3d.plot(0.06 * np.cos(t), 0.06 * np.sin(t), np.zeros(32),
                       color=self.C_LINK[0], alpha=0.4, linewidth=1)

        if trail[0]:
            alphas = np.linspace(0.05, 0.6, len(trail[0]))
            for i in range(1, len(trail[0])):
                self.ax3d.plot(
                    [trail[0][i-1], trail[0][i]],
                    [trail[1][i-1], trail[1][i]],
                    [trail[2][i-1], trail[2][i]],
                    color=self.C_TRAIL, alpha=float(alphas[i]), linewidth=1)

        gr = np.arange(-self.ws_lim, self.ws_lim + 0.2, 0.2)
        for g in gr:
            self.ax3d.plot([g, g], [-self.ws_lim, self.ws_lim], [0, 0],
                           color=self.C_GRID, alpha=0.1, linewidth=0.5)
            self.ax3d.plot([-self.ws_lim, self.ws_lim], [g, g], [0, 0],
                           color=self.C_GRID, alpha=0.1, linewidth=0.5)

        # === Joints ===
        self._draw_panel(self.ax_joints)
        self.ax_joints.text(0.5, 0.95, 'JOINTS', ha='center', va='top',
                            fontsize=10, fontweight='bold', color=self.C_ACCENT,
                            fontfamily='monospace', transform=self.ax_joints.transAxes)

        for i, name in enumerate(['q1', 'q2', 'q3', 'q4', 'q5']):
            y = 0.78 - i * 0.16
            self.ax_joints.text(0.08, y, f'{name}:', fontsize=9, color=self.C_TEXT,
                                fontfamily='monospace', transform=self.ax_joints.transAxes)
            self.ax_joints.text(0.35, y, f'{joints[name]:7.1f}°', fontsize=9,
                                color=self.C_ACCENT, fontfamily='monospace',
                                transform=self.ax_joints.transAxes)

        # === Pose ===
        self._draw_panel(self.ax_pose)
        self.ax_pose.text(0.5, 0.95, 'END EFFECTOR', ha='center', va='top',
                          fontsize=10, fontweight='bold', color=self.C_ACCENT,
                          fontfamily='monospace', transform=self.ax_pose.transAxes)

        for i, (label, val, unit) in enumerate([
            ('X', ee[0], 'm'), ('Y', ee[1], 'm'), ('Z', ee[2], 'm'),
            ('Roll', ee[3], '°'), ('Pitch', ee[4], '°'),
        ]):
            y = 0.75 - i * 0.15
            self.ax_pose.text(0.08, y, f'{label}:', fontsize=9, color=self.C_TEXT,
                              fontfamily='monospace', transform=self.ax_pose.transAxes)
            self.ax_pose.text(0.40, y, f'{val:7.3f} {unit}', fontsize=9,
                              color=self.C_EE, fontfamily='monospace',
                              transform=self.ax_pose.transAxes)

        # === Status ===
        self._draw_panel(self.ax_status)
        self.ax_status.text(0.5, 0.95, 'STATUS', ha='center', va='top',
                            fontsize=10, fontweight='bold', color=self.C_ACCENT,
                            fontfamily='monospace', transform=self.ax_status.transAxes)

        mode_colors = {'jog': '#ffd93d', 'trajectory': '#2ed573', 'idle': '#a0a0a0'}
        jog_color = '#6c5ce7' if self.node.jog_mode == 'relative' else '#00d4ff'

        items = [
            ('Mode', self.node.arm_mode.upper(), mode_colors.get(self.node.arm_mode, '#a0a0a0')),
            ('Jog', self.node.jog_mode.upper(), jog_color),
            ('Traj', 'RUNNING' if self.node.is_executing else 'IDLE',
             '#ff4757' if self.node.is_executing else '#2ed573'),
        ]
        for i, (label, val, col) in enumerate(items):
            y = 0.72 - i * 0.22
            self.ax_status.text(0.08, y, f'{label}:', fontsize=9, color=self.C_TEXT,
                                fontfamily='monospace', transform=self.ax_status.transAxes)
            self.ax_status.text(0.40, y, val, fontsize=10, fontweight='bold',
                                color=col, fontfamily='monospace',
                                transform=self.ax_status.transAxes)

        p = self.node.manager_pose
        self.ax_status.text(
            0.08, 0.12,
            f'Pose: ({p["x"]:.2f}, {p["y"]:.2f}, {p["z"]:.2f})',
            fontsize=7, color='#888888', fontfamily='monospace',
            transform=self.ax_status.transAxes)

        return []


# ======================================================================
# Main
# ======================================================================
def main(args=None):
    rclpy.init(args=args)
    node = ArmSimulator()

    spin_thread = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin_thread.start()

    viz = ArmVisualizer(node)

    from matplotlib.animation import FuncAnimation
    ani = FuncAnimation(viz.fig, viz.update, interval=50, blit=False, cache_frame_data=False)

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()