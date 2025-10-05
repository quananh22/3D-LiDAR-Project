import os
import numpy as np

# Parse label file
def parse_label_file(label_file: str) -> list[dict]: 
    """Parse a label file.
        - type: Describes the type of object (e.g., 'Car', 'Pedestrian', etc.).
        - truncation: Describes the truncation level of the object (0: none, 1: partial, 2: full).
        - occlusion: Describes the occlusion level of the object (0: fully visible, 1: partly occluded, 2: largely occluded, 3: unknown).
        - alpha: Observation angle of the object, ranging [-pi, pi].
        - bbox: 2D bounding box of the object in the image (left, top, right, bottom).
        - dimensions: 3D dimensions of the object (height, width, length).
        - location: 3D location of the object in camera coordinates (x, y, z).
        - rotation_y: Rotation around the Y-axis in camera coordinates, ranging [-pi, pi].
    
    Args:
        label_file (str): Path to the label file.

    Returns:
        list: A list of parsed labels.
    """
    labels = []
    with open(label_file, 'r') as f:
        for line in f:
            parts = line.strip().split(' ')
            obj_type = parts[0]
            truncation = float(parts[1])
            occlusion = int(parts[2])
            alpha = float(parts[3])
            bbox = list(map(float, parts[4:8])) # 2D bounding box (left, top, right, bottom)
            dimensions = list(map(float, parts[8:11]))  # height, width, length
            location = list(map(float, parts[11:14]))  # x, y, z
            rotation_y = float(parts[14])
            label = {
                'type': obj_type,
                'truncation': truncation,
                'occlusion': occlusion,
                'alpha': alpha,
                'bbox': bbox,
                'dimensions': dimensions,
                'location': location,
                'rotation_y': rotation_y
            }
            labels.append(label)
    return labels

# Parse calibration file
def parse_calibration_file(calib_file: str) -> dict:
    """Parse a calibration file.
        - P0, P1, P2, P3: 3x4 projection matrices for the 4 cameras.
        - R0_rect: 3x3 rectification matrix for the cameras.
        - Tr_velo_to_cam: 3x4 matrix to transform points from velodyne coordinates to camera coordinates.
        - Tr_imu_to_velo: 3x4 matrix to transform points from IMU coordinates to velodyne coordinates.

    Args:
        calib_file (str): Path to the calibration file.

    Returns:
        dict: A dictionary containing the parsed calibration data.
    """
    calib_data = {}
    with open(calib_file, 'r') as f:
        for line in f:
            if line.startswith('P0:'):
                calib_data['P0'] = np.array([float(x) for x in line[3:].strip().split(' ')]).reshape(3, 4)
            elif line.startswith('P1:'):
                calib_data['P1'] = np.array([float(x) for x in line[3:].strip().split(' ')]).reshape(3, 4)
            elif line.startswith('P2:'):
                calib_data['P2'] = np.array([float(x) for x in line[3:].strip().split(' ')]).reshape(3, 4)
            elif line.startswith('P3:'):
                calib_data['P3'] = np.array([float(x) for x in line[3:].strip().split(' ')]).reshape(3, 4)
            elif line.startswith('R0_rect:'):
                calib_data['R0_rect'] = np.array([float(x) for x in line[8:].strip().split(' ')]).reshape(3, 3)
            elif line.startswith('Tr_velo_to_cam:'):
                calib_data['Tr_velo_to_cam'] = np.array([float(x) for x in line[16:].strip().split(' ')]).reshape(3, 4)
            elif line.startswith('Tr_imu_to_velo:'):
                calib_data['Tr_imu_to_velo'] = np.array([float(x) for x in line[16:].strip().split(' ')]).reshape(3, 4)
    return calib_data

#Parse point cloud (kitti format) using np.memmap for efficiency 
def load_point_cloud(bin_file: str) -> np.ndarray:
    """Load a point cloud from a binary file.

    Args:
        bin_file (str): Path to the binary file.

    Returns:
        np.ndarray: A Nx4 array where each row represents a point (x, y, z, intensity).
    """
    point_cloud = np.memmap(bin_file, dtype=np.float32, mode='r').reshape(-1, 4)
    return point_cloud
