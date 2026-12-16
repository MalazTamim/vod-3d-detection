from torch.utils.data import Dataset
import os
from mmdet3d.datasets.vod.frame import FrameDataLoader
from mmdet3d.datasets.vod.configuration import KittiLocations
from mmdet3d.datasets.vod.frame import FrameLabels, FrameTransformMatrix
import torch.utils.data as tdata


class ViewOfDelft(Dataset):
    def __init__(self, data_directory, split):#, split="train"
        self.data_directory = data_directory
        self.split = split
        
        self.kitti_locations = KittiLocations(root_dir=data_directory, split=split)#, split="train"

        self.data_loader = FrameDataLoader

        self.frame_transform_matrix= FrameTransformMatrix

        self.frame_labels = FrameLabels

        self.frame_ids = [file.split('.')[0] for file in os.listdir(self.kitti_locations.label_dir) if file.endswith('.txt')]

    def __len__(self):
        return len(self.frame_ids)

    def __getitem__(self, idx):
        out = self.data_loader(kitti_locations=self.kitti_locations, frame_number=self.frame_ids[idx])
        annotation = self.frame_labels(out.raw_labels)
        frame_transformations = self.frame_transform_matrix(out)
        out.annotation = annotation
        out.frame_transformations = frame_transformations
        return out
    
    def collate_vod (self, items):
        return items
    


if __name__ == "__main__":
    root_directory = "data/viewOfDelft"
    dataset = ViewOfDelft(root_directory, split="train")
    loader = tdata.DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        collate_fn = dataset.collate_vod
    )
    for d in loader:
        print(d)
        a = d