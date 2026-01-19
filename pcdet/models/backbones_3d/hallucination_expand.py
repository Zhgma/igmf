import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_scatter
import numpy as np
import pandas as pd
from easydict import EasyDict
from ...utils.spconv_utils import replace_feature, spconv
from pcdet.models.model_utils.unitr_utils import MapImage2Lidar, MapLidar2Image
from pcdet.ops.win_coors.flattened_window_cuda import expand_selected_coords as expand_selected_coords_cuda


class InstanceVoxelHallucination(nn.Module):
    def __init__(self, model_cfg, down_scale):
        super().__init__()
        self.voxel_size = torch.tensor(model_cfg.get('VOXEL_SIZE', [0.3, 0.3, 0.25])) * down_scale
        self.point_cloud_range = torch.tensor(model_cfg.get('POINT_CLOUD_RANGE', [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0]))
        lidar2image_cfg = EasyDict(
            voxel_size=self.voxel_size,
            point_cloud_range=self.point_cloud_range,
            sample_num=model_cfg.get('PROJ_SAMPLE_NUM', 1)
        )
        self.score_thresh=model_cfg.get('SCORE_THRESH', 0.3)
        self.sample_ratio=model_cfg.get('SAMPLE_RATIO', 0.5)
        self.feature_weight=model_cfg.get('FEATURE_WEIGHT', 0.2)
        self.sampling_mode=model_cfg.get('SAMPLING_MODE', 'topk')  # 'topk' or 'weighted'
        self.dim = model_cfg.get('DIM', 128)
        self.img_dim = model_cfg.get('IMG_DIM', 256)
        self.return_indices = model_cfg.get('RETURN_INDICES', False)

        self.out_conv = nn.Sequential(
            nn.Linear(self.img_dim, self.dim),
            nn.ReLU(),
            nn.Linear(self.dim, self.dim),
            nn.LayerNorm(self.dim),
        )


        self.map_lidar2image = MapLidar2Image(lidar2image_cfg)

    def export_for_origin(self, sparse_indices, selected_indices, voxel_size, point_cloud_range, filename="voxel_viz.csv"):
        """
        导出用于 Origin 作图的数据
        :param sparse_indices: 所有体素的索引 [N, 4] (batch, x, y, z)
        :param selected_indices: 被判定为前景的体素在 sparse_indices 中的行号 [M]
        :param voxel_size: [3]
        :param point_cloud_range: [6]
        """
        # 1. 准备物理坐标转换参数
        v_size = np.array(voxel_size)
        pc_range = np.array(point_cloud_range)
        
        # 2. 转换所有点为物理坐标 (假设 index 顺序为 batch, x, y, z)
        # 如果你的顺序是 batch, z, y, x，请相应调整 idx切片
        # 这里计算体素中心点
        xyz_idx = sparse_indices[:, 1:].cpu().numpy()
        coords = xyz_idx * v_size + pc_range[:3] + (v_size / 2)
        
        # 3. 创建标签 (Label)
        # 0 代表背景 (Background), 1 代表前景 (Foreground)
        N = sparse_indices.shape[0]
        labels = np.zeros(N, dtype=int)
        
        # 将被选中的前景索引置为 1
        fg_indices_np = selected_indices.cpu().numpy()
        labels[fg_indices_np] = 1
        
        # 4. 构建 DataFrame
        df = pd.DataFrame(coords, columns=['X', 'Y', 'Z'])
        df['Label'] = labels
        
        # 5. 保存
        # 建议: 为了方便 Origin 处理，我们可以直接保存两个分开的文件，或者保存一个带标签的文件
        df.to_csv(filename, index=False)
        print(f"数据已保存至 {filename}")
        print(f"前景点数: {np.sum(labels)}, 背景点数: {N - np.sum(labels)}")


    def get_projection_logits(self, bcuv, logits, score_thresh=0.3):
        """
        获取Logits并进行阈值过滤
        :param bcuv: [N, 4] 点云投影到图像上的坐标 (batch_idx, N_cam, u, v)
        :param logits: [B, N_cam, H, W] 图像上的 Logits 分数,通过将每张图多个前景mask的n_clusters维度求max得到
        :param score_thresh: float, logits 阈值，只返回大于阈值的体素
        :return: voxel_logits: [N_valid, ] 大于阈值的体素 Logits 分数
        :return: valid_indices: [N_valid, ] 有效投影的全局索引
        """
        B, N_cam, H, W = logits.shape
        N = bcuv.shape[0]
        device = bcuv.device
        
        # 从 bcuv 中提取各个分量
        batch_idx = bcuv[:, 0].long()  # [N]
        cam_idx = bcuv[:, 1].long()    # [N]
        u = bcuv[:, 2] - W             # [N]
        v = bcuv[:, 3] - H             # [N]
        
        voxel_logits = torch.zeros(N, device=device)  # [N, ] 初始化为0,表示未投影到任何图像
        
        # 过滤有效投影点 (在图像范围内)
        mask_valid = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (cam_idx >= 0) & (cam_idx < N_cam)
        
        if not mask_valid.any():
            # 无有效投影，返回空
            return torch.tensor([], device=device), torch.tensor([], dtype=torch.long, device=device)
                
        valid_indices_all = torch.where(mask_valid)[0]

        # 获取有效的索引
        valid_b = batch_idx[mask_valid]
        valid_cam = cam_idx[mask_valid]
        valid_u = u[mask_valid]
        valid_v = v[mask_valid]
        
        # # 采样 logits
        # sampled_val = logits[valid_b, valid_cam, valid_v, valid_u]  # [N_valid, ]
        # voxel_logits[mask_valid] = sampled_val
        
        # # 阈值过滤：只保留大于 score_thresh 的体素
        # mask = voxel_logits > score_thresh
        
        # # 获取所有有效体素的全局索引
        # global_indices = torch.arange(N, device=device, dtype=torch.long)
        # valid_indices = global_indices[mask]
        # filtered_logits = voxel_logits[mask]
        
        # return filtered_logits, valid_indices

    
        # 归一化坐标到 [-1, 1]
        grid_u = 2.0 * valid_u / (W - 1) - 1.0
        grid_v = 2.0 * valid_v / (H - 1) - 1.0
        grid = torch.stack([grid_u, grid_v], dim=-1)  # [N_valid, 2]

        sampled_logits = []
        for b_idx in range(B):
            mask_b = (valid_b == b_idx)
            if mask_b.any():
                # 获取当前 batch 的图像 logits
                img_logits = logits[b_idx, :, :, :]  # [N_cam, H, W]
                
                # 提取该 batch 对应的采样点
                sample_grid = grid[mask_b].unsqueeze(0).unsqueeze(0)  # [1, 1, N_valid, 2]
                cam_indices_b = valid_cam[mask_b]
                
                # 对每个摄像头分别采样
                for cam_id in cam_indices_b.unique():
                    mask_cam = (cam_indices_b == cam_id)
                    cam_grid = sample_grid[:, :, mask_cam, :]  # [1, 1, N_cam, 2]
                    cam_logit = img_logits[cam_id:cam_id+1, :, :].unsqueeze(0)  # [1, 1, H, W]
                    
                    sample = F.grid_sample(cam_logit, cam_grid, align_corners=True, 
                                        mode='bilinear', padding_mode='zeros')
                    sampled_logits.append(sample.squeeze(0).squeeze(0).squeeze(0))
        
        voxel_logits_valid = torch.cat(sampled_logits, dim=0)
        
        # 使用软阈值（保留梯度）
        filtered_logits = F.relu(voxel_logits_valid - score_thresh)
        
        # 获取最终有效索引
        mask_thresh = filtered_logits > 1e-6
        final_indices = valid_indices_all[mask_thresh]
        final_logits = filtered_logits[mask_thresh]
        
        return final_logits, final_indices
    
    def get_foreground_voxel(self, x, batch_dict):
        """
        :param sampling_mode: 'topk' (确定性) 或 'weighted' (随机性)
        """
        # 1. 获取物理坐标
        batch_dict['hw_shape'] = batch_dict['logits'].shape[-2:]  # [H, W]
        batch_dict['voxel_coords'] = x.indices
        ori_coords_height = batch_dict.pop('ori_coords_height', None)  # 避免干扰

        coords_2d, _ = self.map_lidar2image(batch_dict) # [N(num_of_voxel), 3] view_idx, x, y 点云投影到图像上的坐标

        if ori_coords_height is not None:
            batch_dict['ori_coords_height'] = ori_coords_height  # 恢复原始高度信息
        bcuv = torch.cat([x.indices[:, 0:1], coords_2d], dim=1)  # [N, 4] (batch_idx, n_cam, u, v)
        
        # 2. 获取 Logits 分数和有效索引
        logit_scores, valid_indices = self.get_projection_logits(bcuv, batch_dict['logits'], self.score_thresh)  # [N_valid, ], [N_valid, ]
        
        if valid_indices.numel() == 0:
            return valid_indices  # 返回空张量
        
        # 获取候选体素的特征
        candidate_feats = x.features[valid_indices]
        
        # ================= 阶段 2: 计算综合得分 =================
        # 归一化特征强度,参考LION的PatchMerge3D挑选前景点的方法
        feat_norm = torch.norm(candidate_feats, p=2, dim=1)
        if feat_norm.max() > 0:
            feat_norm = feat_norm / feat_norm.max()
        
        # 融合分数: Logits + Feature
        # 注意：对于 weighted 采样，分数必须 > 0
        final_scores = (1 - self.feature_weight) * logit_scores + self.feature_weight * feat_norm
        
        # 计算需要采样的数量
        num_candidates = final_scores.shape[0]
        num_to_sample = int(num_candidates * self.sample_ratio)
        if num_to_sample == 0: 
            return valid_indices[:0]
        
        # ================= 阶段 3: 采样策略选择 =================
        
        if self.sampling_mode == 'topk':
            # --- 策略 A: Top-K (贪婪选择) ---
            # 直接选分数最高的 K 个，确定性强，用于验证/推理或需要高质量前景时
            _, local_indices = torch.topk(final_scores, k=num_to_sample)
            
        elif self.sampling_mode == 'weighted':
            # --- 策略 B: Weighted Random (加权随机) ---
            # 分数越高被选中的概率越大，但低分也有机会。增加多样性，适合训练阶段。
            sampling_weights = final_scores  #> 0 保证非负
            local_indices = torch.multinomial(sampling_weights, num_samples=num_to_sample, replacement=False)
            
        else:
            raise ValueError(f"Unknown sampling mode: {self.sampling_mode}")
            
        # 映射回原始大 Tensor 的索引
        selected_global_indices = valid_indices[local_indices]
        
        return selected_global_indices
    
    def expand_selected_coords(self, x, img_feat_3d, selected_indices, diffusion_scale=4, coords_shift=1):
        """
        使用 CUDA 扩展选中的体素坐标
        :param selected_coords: [M, 4] 选中的体素坐标 (batch_idx, x, y, z)
        :param expand_radius: int, 扩展半径
        :param grid_size: [3], 点云栅格化后的尺寸 (x_size, y_size, z_size)
        :return: expanded_coords: [K, 4] 扩展后的体素坐标
        """
        batch_size = x.batch_size
        d, h, w = x.spatial_shape

        selected_diffusion_feats_list = [x.features.clone()]
        selected_diffusion_coords_list = [x.indices.clone()]

        selected_coords = x.indices[selected_indices]  # [N, 4]

        for b in range(batch_size):
            batch_mask = (selected_coords[:, 0] == b)
            selected_coords_copy = selected_coords[batch_mask].clone()  # [N_b, 4]
            selected_coords_expand = selected_coords_copy.repeat(diffusion_scale, 1) # [N_b * 4, 4]
            selected_feats_expand = torch.zeros(selected_coords_copy.shape[0], self.dim, device=x.features.device) # [N_b * 4, 128]

            selected_coords_expand, selected_feats_expand = expand_selected_coords_cuda(
                selected_coords_copy,
                diffusion_scale,
                coords_shift,
                h, w, d, self.dim,
            )

            selected_diffusion_coords_list.append(selected_coords_expand)
            selected_diffusion_feats_list.append(selected_feats_expand)
        
        coords = torch.cat(selected_diffusion_coords_list)
        final_diffusion_feats = torch.cat(selected_diffusion_feats_list)

        scale_xyz = x.spatial_shape[0] * x.spatial_shape[1] * x.spatial_shape[2]
        scale_yz = x.spatial_shape[0] * x.spatial_shape[1]
        scale_z = x.spatial_shape[0]


        merge_coords = coords[:, 0].int() * scale_xyz + coords[:, 3] * scale_yz + coords[:, 2] * scale_z + coords[:, 1]

        features_expand = final_diffusion_feats

        unq_coords, unq_inv = torch.unique(merge_coords, return_inverse=True, return_counts=False, dim=0)  # unq_coords 按原顺序排列，前 voxel_num 个是原体素
        expand_voxel = torch.ones_like(unq_coords, dtype=torch.bool)
        expand_voxel[unq_inv[:self.voxel_num]] = False  # 标记原始体素位置为 False，只保留扩展体素位置

        unq_coords = unq_coords[expand_voxel].int()
        coords_expand = torch.stack((unq_coords // scale_xyz,
                                    unq_coords % scale_z,
                                    (unq_coords % scale_yz) // scale_z,
                                    (unq_coords % scale_xyz) // scale_yz), dim=1)

        # coords_expand = voxel_coords[expand_voxel]  # 只保留扩展体素坐标
        batch_idx = coords_expand[:, 0]  # [N]
        z_idx = coords_expand[:, 1]      # [N]
        y_idx = coords_expand[:, 2]      # [N]
        x_idx = coords_expand[:, 3]      # [N]
        
        # 结果形状: [N, C]
        features_expand = img_feat_3d[batch_idx, :, z_idx, x_idx, y_idx]
        features_expand = self.out_conv(features_expand)
        x_expand = spconv.SparseConvTensor(
            features=torch.cat([x.features, features_expand]),
            indices=torch.cat([x.indices, coords_expand]),
            spatial_shape=x.spatial_shape,
            batch_size=x.batch_size
        )

        return x_expand
    
    def cancel_hallucinate(self, x):
        """
        取消幻觉扩展，恢复原始体素
        """
        # assert x.indices[:, 0].max() == x.batch_size - 1 and x.indices[:, 0].min() == 0, 'batch size error'
        x_filtered = spconv.SparseConvTensor(
            features=x.features[:self.voxel_num],
            indices=x.indices[:self.voxel_num],
            spatial_shape=x.spatial_shape,
            batch_size=x.batch_size
        )
        # assert x_filtered.indices[:, 0].max() == x_filtered.batch_size - 1 and x_filtered.indices[:, 0].min() == 0, 'x_filtered batch size error'
        
        return x_filtered

    def forward(self, x, img_feat_3d, batch_dict):
        """
        重载 forward 函数，适应 batch_dict 输入
        """
        self.voxel_num = x.indices.shape[0]
        selected_indices = self.get_foreground_voxel(x, batch_dict)

        if selected_indices.numel() == 0:
            x = x
        else:
            x = self.expand_selected_coords(x, img_feat_3d, selected_indices)
        
        # 可选：导出数据用于可视化
        if batch_dict.get('export_voxel_viz', False):
            self.export_for_origin(
                x.indices, x.indices,
                voxel_size=self.voxel_size.cpu().numpy(),
                point_cloud_range=self.point_cloud_range.cpu().numpy(),
                filename=batch_dict.get('voxel_viz_filename', 'voxel_viz.csv')
            )
        if self.return_indices:
            return x, selected_indices
        else:
            return x, None

# ================= 验证代码 =================
def test_strategies():
    # ... (设置模拟数据, 略) ...
    # 为了演示，直接构建一些假分数
    N = 100
    # 模拟经过 Logits 投影后的分数
    # 假设前10个分数很高(前景)，后面的很低(背景)
    mock_scores = torch.rand(N) * 0.2 # 噪声
    mock_scores[:10] = torch.rand(10) * 0.5 + 0.5 # 高分前景
    
    # 模拟 AdvancedVoxelSampler 的内部流程
    print("--- 模拟输入 100 个候选体素，前 10 个是高分前景 ---")
    
    # 策略 A: Top-K
    # 我们期望它总是选中那几个分数最高的
    print("\n[模式: Top-K] 选取 Top 5:")
    values, indices = torch.topk(mock_scores, k=5)
    print(f"选中的索引: {indices.tolist()}")
    print(f"选中的分数: {values.tolist()}") 
    # 结果通常是 [0, 1, 2, 3, 4] 这种确定性的
    
    # 策略 B: Weighted Random
    # 我们期望它大概率选中高分的，但偶尔也会混入几个低分的
    print("\n[模式: Weighted] 选取 5 个 (运行两次看区别):")
    
    for i in range(2):
        idx = torch.multinomial(mock_scores, num_samples=5, replacement=False)
        print(f"第 {i+1} 次选中的索引: {idx.tolist()}")
        # 结果可能是 [0, 2, 45, 1, 8] -> 45 就是那个因为随机性被选中的“幸运儿”

if __name__ == "__main__":
    test_strategies()