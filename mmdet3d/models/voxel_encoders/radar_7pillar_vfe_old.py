import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.runner import force_fp32
# from mmdet3d.models.builder import VFE
# from mmdet3d.models import VFETemplate
# from mmdet3d.models.utils import PFNLayer
from .utils import PFNLayer, get_paddings_indicator
from ..builder import VOXEL_ENCODERS


@VOXEL_ENCODERS.register_module()
class Radar7PillarVFE(nn.Module):
    def __init__(self, model_cfg, voxel_size, point_cloud_range, **kwargs):
        super().__init__(model_cfg=model_cfg)

        num_point_features = 0
        self.use_norm = model_cfg.get('USE_NORM', True)  # whether to use batchnorm in the PFNLayer
        self.use_xyz = model_cfg.get('USE_XYZ', True)
        self.with_distance = model_cfg.get('USE_DISTANCE', False)
        
        ## check if config has the correct params, if not, throw exception
        radar_config_params = ["USE_RCS", "USE_VR", "USE_VR_COMP", "USE_TIME", "USE_ELEVATION"]
        if all(param in model_cfg for param in radar_config_params):
            self.use_RCS = model_cfg.USE_RCS
            self.use_vr = model_cfg.USE_VR
            self.use_vr_comp = model_cfg.USE_VR_COMP
            self.use_time = model_cfg.USE_TIME
            self.use_elevation = model_cfg.USE_ELEVATION
        else:
            raise Exception("config does not have the right parameters, please use a radar config")

        self.available_features = ['x', 'y', 'z', 'rcs', 'v_r', 'v_r_comp', 'time']

        num_point_features += 6  # center_x, center_y, center_z, mean_x, mean_y, mean_z, time, we need 6 new

        self.x_ind = self.available_features.index('x')
        self.y_ind = self.available_features.index('y')
        self.z_ind = self.available_features.index('z')
        self.rcs_ind = self.available_features.index('rcs')
        self.vr_ind = self.available_features.index('v_r')
        self.vr_comp_ind = self.available_features.index('v_r_comp')
        self.time_ind = self.available_features.index('time')

        self.selected_indexes = []
        if self.use_xyz:
            num_point_features += 3
            self.selected_indexes.extend((self.x_ind, self.y_ind, self.z_ind))

        if self.use_RCS:
            num_point_features += 1
            self.selected_indexes.append(self.rcs_ind)

        if self.use_vr:
            num_point_features += 1
            self.selected_indexes.append(self.vr_ind)

        if self.use_vr_comp:
            num_point_features += 1
            self.selected_indexes.append(self.vr_comp_ind)

        if self.use_time:
            num_point_features += 1
            self.selected_indexes.append(self.time_ind)

        self.selected_indexes = torch.LongTensor(self.selected_indexes)

        self.num_filters = model_cfg.NUM_FILTERS
        assert len(self.num_filters) > 0
        num_filters = [num_point_features] + list(self.num_filters)

        pfn_layers = []
        for i in range(len(num_filters) - 1):
            in_filters = num_filters[i]
            out_filters = num_filters[i + 1]
            pfn_layers.append(
                PFNLayer(in_filters, out_filters, self.use_norm, last_layer=(i >= len(num_filters) - 2))
            )
        self.pfn_layers = nn.ModuleList(pfn_layers)

        ## saving size of the voxel
        self.voxel_x = voxel_size[0]
        self.voxel_y = voxel_size[1]
        self.voxel_z = voxel_size[2]

        ## saving offsets, start of point cloud in x, y, z + half a voxel, e.g. in y it starts around -39 m
        self.x_offset = self.voxel_x / 2 + point_cloud_range[0]
        self.y_offset = self.voxel_y / 2 + point_cloud_range[1]
        self.z_offset = self.voxel_z / 2 + point_cloud_range[2]

    def get_output_feature_dim(self):
        return self.num_filters[-1]

    # def get_paddings_indicator(self, actual_num, max_num, axis=0):
    #     actual_num = torch.unsqueeze(actual_num, axis + 1)
    #     max_num_shape = [1] * len(actual_num.shape)
    #     max_num_shape[axis + 1] = -1
    #     max_num = torch.arange(max_num, dtype=torch.int, device=actual_num.device).view(max_num_shape)
    #     paddings_indicator = actual_num.int() > max_num
    #     return paddings_indicator

    @force_fp32(out_fp16=True)
    def forward(self, features, num_points, coors):
         ## coordinate system notes
    # x is pointing forward, y is left right, z is up down
    # spconv returns voxel_coords as  [batch_idx, z_idx, y_idx, x_idx], that is why coords is indexed backwards

        if not self.use_elevation:
            features[:, :, self.z_ind] = 0

        orig_xyz = features[:, :, :self.z_ind + 1]

        # calculate mean of points in pillars for x y z and save the offset from the mean
    # Note: they do not take the mean directly, as each pillar is filled up with 0-s. Instead, they sum and divide by num of points
        points_mean = orig_xyz.sum(dim=1, keepdim=True) / num_points.type_as(features).view(-1, 1, 1)
        f_cluster = orig_xyz - points_mean

        # calculate center for each pillar and save points' offset from the center. voxel_coordinate * voxel size + offset should be the center of pillar (coords are indexed backwards)
        f_center = torch.zeros_like(orig_xyz)
        f_center[:, :, 0] = features[:, :, self.x_ind] - (coors[:, 3].to(features.dtype).unsqueeze(1) * self.voxel_x + self.x_offset)
        f_center[:, :, 1] = features[:, :, self.y_ind] - (coors[:, 2].to(features.dtype).unsqueeze(1) * self.voxel_y + self.y_offset)
        f_center[:, :, 2] = features[:, :, self.z_ind] - (coors[:, 1].to(features.dtype).unsqueeze(1) * self.voxel_z + self.z_offset)

        features = features[:, :, self.selected_indexes]

        features_ls = [features, f_cluster, f_center]
        if self.with_distance: # if with_distance is true, include range to the points as well
            points_dist = torch.norm(orig_xyz, 2, 2, keepdim=True)
            features_ls.append(points_dist)

        features = torch.cat(features_ls, dim=-1)
        voxel_count = features.shape[1]
        mask = self.get_paddings_indicator(num_points, voxel_count, axis=0)
        mask = torch.unsqueeze(mask, -1).type_as(features)
        features *= mask

        for pfn in self.pfn_layers:
            features = pfn(features)
        features = features.squeeze()
        return features
