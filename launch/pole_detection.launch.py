import os
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    # Get the venv Python path
    venv_path = '/home/miguel/multipacha_ws/venv_ros2'
    python_path = os.path.join(venv_path, 'lib/python3.12/site-packages')
    
    # Add to PYTHONPATH
    env = os.environ.copy()
    if 'PYTHONPATH' in env:
        env['PYTHONPATH'] = f"{python_path}:{env['PYTHONPATH']}"
    else:
        env['PYTHONPATH'] = python_path
    
    # Config file path
    try:
        config_file = os.path.join(
            get_package_share_directory('pole_detection'),
            'config',
            'detector.yaml'
        )
    except:
        config_file = os.path.join(
            os.path.dirname(__file__), '..', 'config', 'detector.yaml'
        )
    
    pole_detection_node = Node(
        package='pole_detection',
        executable='pole_detection_inference',
        name='segmentation_mask_node',
        output='screen',
        parameters=[{'config_file': config_file}],
        additional_env=env
    )
    
    # Remap camera_info for RViz2 compatibility
    camera_info_remap = Node(
        package='topic_tools',
        executable='relay',
        name='camera_info_relay',
        arguments=['/camera_left/image_raw/camera_info', '/camera_left/camera_info'],
        output='screen'
    )
    
    return LaunchDescription([
        pole_detection_node,
        camera_info_remap,
    ])
