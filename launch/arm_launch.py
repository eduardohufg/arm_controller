from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():

    coordinator_node = Node(
        package='arm_controller',
        executable='arm_coordinator',
        name='arm_coordinator',
        output='screen',
        parameters=[{
            'sync_rate': 20.0,
            'min_time': 0.1,
            'deadband_deg': 0.5,

            'j1_counts_per_deg': 4096.0 / 360.0,
            'j1_max_velocity': 30.0,
            'j1_min_velocity': 1.0,

            'j2_counts_per_deg': 864000.0 / 150.0,
            'j2_max_velocity': 300.0,
            'j2_min_velocity': 20.0,

            'j3_counts_per_deg': 864000.0 / 150.0,
            'j3_max_velocity': 300.0,
            'j3_min_velocity': 20.0,

            'j4_counts_per_deg': (3618.0 - 205.0) / 300.0,
            'j4_max_velocity': 30.0,
            'j4_min_velocity': 3.0,
            }],
    )

    interpolator_node = Node(
        name='cartesian_interpolator',
        package='arm_controller',
        executable='cartesian_interpolator',
        output='screen',
        parameters=[{
            # Link lengths in meters — UPDATE THESE
            'l1': 0.10,
            'l2': 0.43,
            'l3': 0.43,
            'l4': 0.213,

            # Interpolation
            'step_size': 0.005,          # 1 cm between waypoints
            'waypoint_rate': 10.0,      # Hz
            'orientation_step': 0.05,   # rad max per waypoint

            # Home position (degrees)
            'home_q1': 0.0,
            'home_q2': 0.0,
            'home_q3': 0.0,
            'home_q4': 0.0,
            'home_q5': 0.0,

            # Options
            'enable_direct_mode': True,
            'feedback_timeout': 5.0,
            }],
    )


    cartesian_jogger_node = Node(
        package='arm_controller',
        executable='cartesian_jog',
        name='cartesian_jogger',
        output='screen',
        parameters=[{
            'l1': 0.10, 'l2': 0.43, 'l3': 0.43, 'l4': 0.213,
            'control_rate': 10.0,
            'max_linear_vel': 0.1,
            'max_angular_vel': 0.5,
            'vel_timeout': 0.5,
            'x_min': -2.0, 'x_max': 2.0,
            'y_min': -2.0, 'y_max': 2.0,
            'z_min': -2.0,  'z_max': 2.0,
    }],
    )

    arm_manager_node = Node(
        package='arm_controller',
        executable='arm_manager',
        name='arm_manager',
        output='screen',
        parameters=[{
            # Link lengths
            'l1': 0.10,
            'l2': 0.43,
            'l3': 0.43,
            'l4': 0.213,

            # Jog parameters
            'jog_rate': 10.0,
            'max_linear_vel': 0.05,
            'max_angular_vel': 0.5,
            'deadzone': 0.001,
            'vel_timeout': 0.5,
            'default_jog_mode': 'cartesian',

            # Trajectory parameters
            'step_size': 0.005,
            'waypoint_rate': 10.0,
            'orientation_step': 0.05,

            # Home position (degrees)
            'home_q1': 0.0,
            'home_q2': 0.0,
            'home_q3': 0.0,
            'home_q4': 0.0,
            'home_q5': 0.0,

            # Workspace limits
            'x_min': -2.0, 'x_max': 2.0,
            'y_min': -2.0, 'y_max': 2.0,
            'z_min': -2.0,  'z_max': 2.0,
            'pitch_min': -1.57, 'pitch_max': 1.57,

            # Init
            'feedback_timeout': 5.0,
            'default_mode': 'jog',
    }],
    )


    return LaunchDescription([arm_manager_node])