import os

class KittiLocations:
    """
    This class contains the information regarding the locations of data for the dataset.
    """

    def __init__(self, root_dir: str, split: str = 'train', output_dir: str = None, frame_set_path: str = None, pred_dir: str = None):
        """
        Constructor which based on a few parameters defines the locations of possible data.
        :param root_dir: The root directory of the dataset.
        :param split: The dataset split, can be 'train', 'val', or 'test'.
        :param output_dir: Optional parameter of the location where output such as pictures should be generated.
        :param frame_set_path: Optional parameter of the text file of which output should be generated.
        :param pred_dir: Optional parameter of the locations of the prediction labels.
        """

        # Validate split
        if split not in ['train', 'val', 'test']:
            raise ValueError("Invalid split. Expected 'train', 'val', or 'test'.")
        
        directory_map = {
            'train': 'training',
            'val': 'validation',
            'test': 'testing'
        }

        # Input parameters
        self.root_dir: str = root_dir
        self.split: str = split
        self.output_dir: str = output_dir
        self.frame_set_path: str = frame_set_path
        self.pred_dir: str = pred_dir

        # Define the sub-folder based on the split
        sub_folder = directory_map.get(split)

        # Automatically defined variables. The location of sub-folders can be customized here.
        # Current definitions are based on the recommended locations.
        self.camera_dir = os.path.join(self.root_dir, 'lidar', sub_folder, 'image_2')

        self.lidar_dir = os.path.join(self.root_dir, 'lidar', sub_folder, 'velodyne')
        self.lidar_calib_dir = os.path.join(self.root_dir, 'lidar', sub_folder, 'calib')

        self.radar_dir = os.path.join(self.root_dir, 'radar', sub_folder, 'velodyne')
        self.radar_calib_dir = os.path.join(self.root_dir, 'radar', sub_folder, 'calib')

        self.pose_dir = os.path.join(self.root_dir, 'lidar', sub_folder, 'pose')
        self.pose_calib_dir = os.path.join(self.root_dir, 'lidar', sub_folder, 'calib')

        self.label_dir = os.path.join(self.root_dir, 'lidar', sub_folder, 'label_2')