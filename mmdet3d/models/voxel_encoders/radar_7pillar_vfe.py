import torch
from mmcv.cnn import build_norm_layer
from mmcv.ops import DynamicScatter
from mmcv.runner import force_fp32
from torch import nn

from .. import builder
from ..builder import VOXEL_ENCODERS
from .utils import VFELayer, PFNLayer, get_paddings_indicator


# @VOXEL_ENCODERS.register_module()
# class Radar7PillarVFE(nn.Module):
#     """Voxel feature encoder used in DV-SECOND.

#     It encodes features of voxels and their points. It could also fuse
#     image feature into voxel features in a point-wise manner.

#     Args:
#         in_channels (int, optional): Input channels of VFE. Defaults to 4.
#         feat_channels (list(int), optional): Channels of features in VFE.
#         with_distance (bool, optional): Whether to use the L2 distance
#             of points to the origin point. Defaults to False.
#         with_cluster_center (bool, optional): Whether to use the distance
#             to cluster center of points inside a voxel. Defaults to False.
#         with_voxel_center (bool, optional): Whether to use the distance to
#             center of voxel for each points inside a voxel. Defaults to False.
#         voxel_size (tuple[float], optional): Size of a single voxel.
#             Defaults to (0.2, 0.2, 4).
#         point_cloud_range (tuple[float], optional): The range of points
#             or voxels. Defaults to (0, -40, -3, 70.4, 40, 1).
#         norm_cfg (dict, optional): Config dict of normalization layers.
#         mode (str, optional): The mode when pooling features of points inside a
#             voxel. Available options include 'max' and 'avg'.
#             Defaults to 'max'.
#         fusion_layer (dict, optional): The config dict of fusion layer
#             used in multi-modal detectors. Defaults to None.
#         return_point_feats (bool, optional): Whether to return the
#             features of each points. Defaults to False.
#     """

#     def __init__(self,
#                  in_channels=7,
#                  feat_channels=[],
#                  with_distance=False,
#                  with_cluster_center=False,
#                  with_voxel_center=False,
#                  voxel_size=(0.2, 0.2, 4),
#                  point_cloud_range=(0, -40, -3, 70.4, 40, 1),
#                  norm_cfg=dict(type='BN1d', eps=1e-3, momentum=0.01),
#                  mode='max',
#                  fusion_layer=None,
#                  return_point_feats=False,
#                  use_xyz = True,
#                  use_RCS = True,
#                  use_vr = True,
#                  use_vr_comp = True,
#                  use_time = True,
#                  use_elevation = True
#                  ):
        
#         super(Radar7PillarVFE, self).__init__()
#         assert len(feat_channels) > 0

#         if with_cluster_center:
#             in_channels += 3
#         if with_voxel_center:
#             in_channels += 3
#         if with_distance:
#             in_channels += 1
#         self.in_channels = in_channels
#         self._with_distance = with_distance
#         self._with_cluster_center = with_cluster_center
#         self._with_voxel_center = with_voxel_center
#         self.return_point_feats = return_point_feats
#         self.fp16_enabled = False
#         #Added
#         self.use_xyz= use_xyz
#         self.use_RCS = use_RCS
#         self.use_vr = use_vr
#         self.use_vr_comp = use_vr_comp
#         self.use_time = use_time
#         self.use_elevation= use_elevation


#         ##Added
#         num_point_features = 0
#         self.selected_indexes = []

#         self.available_features = ['x', 'y', 'z', 'rcs', 'v_r', 'v_r_comp', 'time']

#         num_point_features += 6  # center_x, center_y, center_z, mean_x, mean_y, mean_z, time, we need 6 new

#         self.x_ind = self.available_features.index('x')
#         self.y_ind = self.available_features.index('y')
#         self.z_ind = self.available_features.index('z')
#         self.rcs_ind = self.available_features.index('rcs')
#         self.vr_ind = self.available_features.index('v_r')
#         self.vr_comp_ind = self.available_features.index('v_r_comp')
#         self.time_ind = self.available_features.index('time')


#         if self.use_xyz:  # if x y z coordinates are used, add 3 channels and save the indexes
#             num_point_features += 3  # x, y, z
#             self.selected_indexes.extend((self.x_ind, self.y_ind, self.z_ind))  # adding x y z channels to the indexes

#         if self.use_RCS:  # add 1 if RCS is used and save the indexes
#             num_point_features += 1
#             self.selected_indexes.append(self.rcs_ind)  # adding  RCS channels to the indexes

#         if self.use_vr:  # add 1 if vr is used and save the indexes. Note, we use compensated vr!
#             num_point_features += 1
#             self.selected_indexes.append(self.vr_ind)  # adding  v_r_comp channels to the indexes

#         if self.use_vr_comp:  # add 1 if vr is used (as proxy for sensor cue) and save the indexes
#             num_point_features += 1
#             self.selected_indexes.append(self.vr_comp_ind)

#         if self.use_time:  # add 1 if time is used and save the indexes
#             num_point_features += 1
#             self.selected_indexes.append(self.time_ind)  # adding  time channel to the indexes
        
#         print("number of point features used: " + str(num_point_features))
#         print("6 of these are 2 * (x y z)  coordinates realtive to mean and center of pillars")
#         print(str(len(self.selected_indexes)) + " are selected original features: ")

#         for k in self.selected_indexes:
#             print(str(k) + ": " + self.available_features[k])


#         self.selected_indexes = torch.LongTensor(self.selected_indexes)  # turning used indexes into Tensor

#         # Need pillar (voxel) size and x/y offset to calculate pillar offset
#         self.vx = voxel_size[0]
#         self.vy = voxel_size[1]
#         self.vz = voxel_size[2]
#         self.x_offset = self.vx / 2 + point_cloud_range[0]
#         self.y_offset = self.vy / 2 + point_cloud_range[1]
#         self.z_offset = self.vz / 2 + point_cloud_range[2]
#         self.point_cloud_range = point_cloud_range
#         self.scatter = DynamicScatter(voxel_size, point_cloud_range, True)

#         feat_channels = [self.in_channels] + list(feat_channels)
#         vfe_layers = []
#         for i in range(len(feat_channels) - 1):
#             in_filters = feat_channels[i]
#             out_filters = feat_channels[i + 1]
#             if i > 0:
#                 in_filters *= 2
#             # TODO: pass norm_cfg to VFE
#             # norm_name, norm_layer = build_norm_layer(norm_cfg, out_filters)
#             if i == (len(feat_channels) - 2):
#                 cat_max = False
#                 max_out = True
#                 if fusion_layer:
#                     max_out = False
#             else:
#                 max_out = True
#                 cat_max = True
#             vfe_layers.append(
#                 VFELayer(
#                     in_filters,
#                     out_filters,
#                     norm_cfg=norm_cfg,
#                     max_out=max_out,
#                     cat_max=cat_max))
#             self.vfe_layers = nn.ModuleList(vfe_layers)
#         self.num_vfe = len(vfe_layers)

#         self.fusion_layer = None
#         if fusion_layer is not None:
#             self.fusion_layer = builder.build_fusion_layer(fusion_layer)

#     @force_fp32(out_fp16=True)
#     def forward(self,
#                 features,
#                 num_points,
#                 coors,
#                 img_feats=None,
#                 img_metas=None):
#         """Forward functions.

#         Args:
#             features (torch.Tensor): Features of voxels, shape is MxNxC.
#             num_points (torch.Tensor): Number of points in each voxel.
#             coors (torch.Tensor): Coordinates of voxels, shape is Mx(1+NDim).
#             img_feats (list[torch.Tensor], optional): Image features used for
#                 multi-modality fusion. Defaults to None.
#             img_metas (dict, optional): [description]. Defaults to None.

#         Returns:
#             tuple: If `return_point_feats` is False, returns voxel features and
#                 its coordinates. If `return_point_feats` is True, returns
#                 feature of each points inside voxels.
#         """
        

#         if not self.use_elevation:  # if we ignore elevation (z) and v_z
#             features[:, :, self.z_ind] = 0  # set z to zero before doing anything

#         features_ls = [features]


#         orig_xyz = features[:, :, :self.z_ind + 1]  # selecting x y z
        
#         # Find distance of x, y, and z from cluster center
#         if self._with_cluster_center:
#             points_mean = (
#                 orig_xyz.sum(dim=1, keepdim=True) / #features[:, :, :3]
#                 num_points.type_as(features).view(-1, 1, 1))
#             # TODO: maybe also do cluster for reflectivity
#             f_cluster = orig_xyz  - points_mean # features[:, :, :3]
#             features_ls.append(f_cluster)

#         # Find distance of x, y, and z from pillar center
#         if self._with_voxel_center:
#             # f_center = torch.zeros_like(orig_xyz)
#             f_center = orig_xyz.new_zeros(#features
#                 size=(orig_xyz.size(0), orig_xyz.size(1), 3))
#             f_center[:, :, 0] = features[:, :,  self.x_ind] - (
#                 coors[:, 3].type_as(features).unsqueeze(1) * self.vx +
#                 self.x_offset)
#             f_center[:, :, 1] = features[:, :, self.y_ind] - (
#                 coors[:, 2].type_as(features).unsqueeze(1) * self.vy +
#                 self.y_offset)
#             f_center[:, :, 2] = features[:, :, self.z_ind] - (
#                 coors[:, 1].type_as(features).unsqueeze(1) * self.vz +
#                 self.z_offset)
#             features_ls.append(f_center)

#         features = features[:, :, self.selected_indexes] # filtering for used features

#         if self._with_distance:
#             points_dist = torch.norm(orig_xyz, 2, 2, keepdim=True)
#             features_ls.append(points_dist)

#         # Combine together feature decorations
#         voxel_feats = torch.cat(features_ls, dim=-1)
#         # The feature decorations were calculated without regard to whether
#         # pillar was empty.
#         # Need to ensure that empty voxels remain set to zeros.
#         voxel_count = voxel_feats.shape[1]
#         mask = get_paddings_indicator(num_points, voxel_count, axis=0)
#         voxel_feats *= mask.unsqueeze(-1).type_as(voxel_feats)

#         for i, vfe in enumerate(self.vfe_layers):
#             voxel_feats = vfe(voxel_feats)

#         if (self.fusion_layer is not None and img_feats is not None):
#             voxel_feats = self.fusion_with_mask(features, mask, voxel_feats,
#                                                 coors, img_feats, img_metas)

#         return voxel_feats

#     def fusion_with_mask(self, features, mask, voxel_feats, coors, img_feats,
#                          img_metas):
#         """Fuse image and point features with mask.

#         Args:
#             features (torch.Tensor): Features of voxel, usually it is the
#                 values of points in voxels.
#             mask (torch.Tensor): Mask indicates valid features in each voxel.
#             voxel_feats (torch.Tensor): Features of voxels.
#             coors (torch.Tensor): Coordinates of each single voxel.
#             img_feats (list[torch.Tensor]): Multi-scale feature maps of image.
#             img_metas (list(dict)): Meta information of image and points.

#         Returns:
#             torch.Tensor: Fused features of each voxel.
#         """
#         # the features is consist of a batch of points
#         batch_size = coors[-1, 0] + 1
#         points = []
#         for i in range(batch_size):
#             single_mask = (coors[:, 0] == i)
#             points.append(features[single_mask][mask[single_mask]])

#         point_feats = voxel_feats[mask]
#         point_feats = self.fusion_layer(img_feats, points, point_feats,
#                                         img_metas)

#         voxel_canvas = voxel_feats.new_zeros(
#             size=(voxel_feats.size(0), voxel_feats.size(1),
#                   point_feats.size(-1)))
#         voxel_canvas[mask] = point_feats
#         out = torch.max(voxel_canvas, dim=1)[0]

#         return out

#From github repo
@VOXEL_ENCODERS.register_module()
class Radar7PillarVFE(nn.Module):#Radar7PillarFeatureNet
    def __init__(self,
                 in_channels = 4,
                 feat_channels= (64, ),
                 with_distance = False,
                 with_cluster_center = True,
                 with_voxel_center= True,
                 voxel_size= (0.2, 0.2, 4),
                 point_cloud_range = (0, -40, -3, 70.4, 40, 1),
                 norm_cfg = dict(
                     type='BN1d', eps=1e-3, momentum=0.01),
                 mode = 'max',
                 legacy = True,
                 use_xyz = True,
                 use_rcs = True,
                 use_vr = True,
                 use_vr_comp= True,
                 use_time = True,
                 use_elevation = True,
                 ):
        super(Radar7PillarVFE, self).__init__()

        self.use_xyz = use_xyz
        self.use_rcs = use_rcs
        self.use_vr = use_vr
        self.use_vr_comp = use_vr_comp
        self.use_time = use_time
        self.use_elevation = use_elevation

        assert len(feat_channels) > 0
        # self.legacy = legacy
        self.legacy = False
        in_channels = 0
        self.selected_indexes = []
        available_features = ['x', 'y', 'z', 'rcs', 'v_r', 'v_r_comp', 'time']
        in_channels += 6 # center_x, center_y, center_z, mean_x, mean_y, mean_z, time, we need 6 new
        self.x_ind = available_features.index('x')
        self.y_ind = available_features.index('y')
        self.z_ind = available_features.index('z')
        self.rcs_ind = available_features.index('rcs')
        self.vr_ind = available_features.index('v_r')
        self.vr_comp_ind = available_features.index('v_r_comp')
        self.time_ind = available_features.index('time')

        if self.use_xyz:  # if x y z coordinates are used, add 3 channels and save the indexes
            in_channels += 3  # x, y, z
            self.selected_indexes.extend((self.x_ind, self.y_ind, self.z_ind))  # adding x y z channels to the indexes

        if self.use_rcs:  # add 1 if RCS is used and save the indexes
            in_channels += 1
            self.selected_indexes.append(self.rcs_ind)  # adding  RCS channels to the indexes

        if self.use_vr:  # add 1 if vr is used and save the indexes. Note, we use compensated vr!
            in_channels += 1
            self.selected_indexes.append(self.vr_ind)  # adding  v_r_comp channels to the indexes

        if self.use_vr_comp:  # add 1 if vr is used (as proxy for sensor cue) and save the indexes
            in_channels += 1
            self.selected_indexes.append(self.vr_comp_ind)

        if self.use_time:  # add 1 if time is used and save the indexes
            in_channels += 1
            self.selected_indexes.append(self.time_ind)  # adding  time channel to the indexes
        
        self.selected_indexes = torch.LongTensor(self.selected_indexes)
        self._with_voxel_center = with_voxel_center
        self._with_distance = with_distance

        self.in_channels = in_channels
        feat_channels = [in_channels] + list(feat_channels)
        pfn_layers = []
        for i in range(len(feat_channels) - 1):
            in_filters = feat_channels[i]
            out_filters = feat_channels[i + 1]
            if i < len(feat_channels) - 2:
                last_layer = False
            else:
                last_layer = True
            pfn_layers.append(
                PFNLayer(
                    in_filters,
                    out_filters,
                    norm_cfg=norm_cfg,
                    last_layer=last_layer,
                    mode=mode))
        self.pfn_layers = nn.ModuleList(pfn_layers)

        # Need pillar (voxel) size and x/y offset in order to calculate offset
        self.vx = voxel_size[0]
        self.vy = voxel_size[1]
        self.vz = voxel_size[2]
        self.x_offset = self.vx / 2 + point_cloud_range[0]
        self.y_offset = self.vy / 2 + point_cloud_range[1]
        self.z_offset = self.vz / 2 + point_cloud_range[2]
        self.point_cloud_range = point_cloud_range

        ### LOGGING USED FEATURES ###
        print("number of point features used: " + str(in_channels))
        print("6 of these are 2 * (x y z)  coordinates realtive to mean and center of pillars")
        print(str(len(self.selected_indexes)) + " are selected original features: ")

        for k in self.selected_indexes:
            print(str(k) + ": " + available_features[k])

    def forward(self, features, num_points, coors, *args, **kwargs):
        if not self.use_elevation:  # if we ignore elevation (z) and v_z
            features[:, :, self.z_ind] = 0  # set z to zero before doing anything
        # features_ls = [features]
        
        points_mean = features[:, :, :self.z_ind + 1].sum(
            dim=1, keepdim=True) / num_points.type_as(features).view(
                -1, 1, 1)
        f_cluster = features[:, :, :3] - points_mean
        # features_ls.append(f_cluster)


        # Find distance of x, y, and z from pillar center
        dtype = features.dtype
        if self._with_voxel_center: #need to be True
            if not self.legacy: #self.legacy must = False
                f_center = torch.zeros_like(features[:, :, :3])
                f_center[:, :, 0] = features[:, :, 0] - (
                    coors[:, 3].to(dtype).unsqueeze(1) * self.vx +
                    self.x_offset)
                f_center[:, :, 1] = features[:, :, 1] - (
                    coors[:, 2].to(dtype).unsqueeze(1) * self.vy +
                    self.y_offset)
                f_center[:, :, 2] = features[:, :, 2] - (
                    coors[:, 1].to(dtype).unsqueeze(1) * self.vz +
                    self.z_offset)
            else:
                raise ValueError("legacy must be False")
        else:
            raise ValueError("_with_voxel_center must be True")
        # features_ls.append(f_center)

        features = features[:, :, self.selected_indexes] # filtering for used feature #in test: (166, 10, 7) , but in train: (2641, 10, 7)
        features_ls = [features, f_cluster, f_center]

        if self._with_distance:
            points_dist = torch.norm(features[:, :, :3], 2, 2, keepdim=True)
            features_ls.append(points_dist)

        # Combine together feature decorations
        features = torch.cat(features_ls, dim=-1) #(num of non-empty pillars, 10, 13)
        # The feature decorations were calculated without regard to whether
        # pillar was empty. Need to ensure that
        # empty pillars remain set to zeros.
        voxel_count = features.shape[1]
        mask = get_paddings_indicator(num_points, voxel_count, axis=0)
        mask = torch.unsqueeze(mask, -1).type_as(features)
        features *= mask

        for pfn in self.pfn_layers:
            features = pfn(features, num_points)

        return features.squeeze(1)