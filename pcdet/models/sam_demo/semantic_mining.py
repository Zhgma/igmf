import os
import cv2
import kornia
import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from sklearn.cluster import KMeans
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from nuscenes.utils.data_classes import LidarPointCloud
from segment_anything import sam_model_registry
from mobile_sam import sam_model_registry as mobile_sam_model_registry
from segment_anything.utils.transforms import ResizeLongestSide
from ...utils import sim_min_loss
import warnings
warnings.filterwarnings('ignore')
# torch.Tensor.__repr__ = lambda self: f"Tensor(shape={list(self.shape)}, dtype={self.dtype}, device={self.device})"

def build_semantic_miner(configs, nusc_root=None, version='v1.0-trainval', is_show=False):
    senmantic_miner = SemanticMiner(configs)
    return senmantic_miner

def se3_from_quat_trans(quat_wxyz, trans_xyz):
    """由四元数(w,x,y,z)和平移(x,y,z)构造 4x4 SE3 矩阵"""
    T = np.eye(4, dtype=np.float64)
    R = Quaternion(quat_wxyz).rotation_matrix  # 3x3
    T[:3, :3] = R
    T[:3, 3] = np.array(trans_xyz, dtype=np.float64)
    return T

def select_points(points, k, method='fps', device='cuda'):
    """
    从点集中选择 k 个点（全 torch 实现）
    
    Args:
        points: torch.Tensor (N, 2)，N 个 (x, y) 坐标
        k: 需要选择的点数
        method: 'fps', 'kmeans', 'random'
        device: torch device
    
    Returns:
        selected_indices: torch.Tensor (k,)，选中的点索引
    """
    if isinstance(points, np.ndarray):
        points = torch.from_numpy(points).to(device).float()
    else:
        points = points.to(device).float()
    
    N = points.shape[0]
    if N == 0:
        return None
    if N <= k:
        # 如果点数少于 k，则返回所有点，并通过重复补全到 k 个
        indices = torch.arange(N, device=device)
        repeat_count = (k // N) + 1
        indices = torch.tile(indices, (repeat_count,))[:k]
        return points[indices]
        
    if method == 'random':
        # 随机采样
        indices = torch.randperm(N, device=device)[:k]

    elif method == 'fps':
        # 最远点采样 (Farthest Point Sampling)
        # 随机选第一个点
        first_idx = torch.randint(0, N, (1,), device=device)
        indices = [first_idx.item()]
        
        # 初始化距离为无穷大
        distances = torch.full((N,), float('inf'), device=device, dtype=torch.float32)
        
        for _ in range(k - 1):
            current_pt = points[int(indices[-1])]  # (2,)
            # 计算所有点到当前点的欧氏距离平方
            dist_to_current = torch.sum((points - current_pt.unsqueeze(0))**2, dim=1)
            # 更新每个点到"已选点集"的最短距离
            distances = torch.minimum(distances, dist_to_current)
            # 选出距离最大的点
            farthest_idx = torch.argmax(distances).item()
            indices.append(farthest_idx)
        

    elif method == 'kmeans':
        if k >= N:
            # 如果点数少于 k，则返回所有点，并通过重复补全到 k 个
            indices = torch.arange(N, device=device)
            repeat_count = (k // N) + 1
            indices = torch.tile(indices, (repeat_count,))[:k]
            return points[indices]
        # K-Means 聚类
        kmeans = KMeans(n_clusters=k, n_init=10).fit(points.cpu().numpy())
        # cluster_ids, centers = kmeans(X=points, num_clusters=k, distance='euclidean', device=device)
        centers = torch.from_numpy(kmeans.cluster_centers_).to(device).float()
        
        # 计算所有点和质心的距离
        dists = torch.cdist(centers, points)  # (k, N)
        # 对每个质心，找最近的点
        indices = torch.argmin(dists, dim=1)  # (k,)
    
    else:
        raise ValueError(f"Unknown method: {method}")
    
    return points[indices]


def bev_ccl_clustering(pts_h, z_g=None, resolution=0.4, pc_range=[-54.0, -54.0, -5.0, 54.0, 54.0, 3.0], min_points=5, device='cuda', debug=False):
    """
    对 BEV 视角下的点云 (x, y) 进行 CCL (Connected Component Labeling) 聚类，返回每个簇的点索引。

    Args:
        pts_h: 点云 torch.Tensor (4, N) [x, y, z, 1]
        z_g: 可选的地面高度阈值，仅处理 Z >= z_g 的点
        resolution: BEV 栅格分辨率 (米)
        pc_range: 点云范围 [x_min, y_min, z_min, x_max, y_max, z_max]
        min_points: 最小点数，过滤掉小于该值的簇
        device: torch device

    Returns:
        clusters: list[torch.Tensor]，长度为 n_clusters；每个元素是该簇的原始点索引 (1D LongTensor)
    """
    # 确保输入是 torch.Tensor
    if not isinstance(pts_h, torch.Tensor):
        pts_h = torch.from_numpy(pts_h).float().to(device)
    else:
        pts_h = pts_h.to(device)

    if not isinstance(pc_range, torch.Tensor):
        pc_range = torch.tensor(pc_range, device=device).float()

    N = pts_h.shape[1]
    orig_indices = torch.arange(N, device=device)

    # 可选的地面点过滤（保留原始索引映射）
    if z_g is not None:
        mask_z = pts_h[2, :] >= z_g
    else:
        mask_z = torch.ones(N, dtype=torch.bool, device=device)

    pc_f = pts_h[:, mask_z]
    idx_after_z = orig_indices[mask_z]

    # 计算栅格维度 (H, W)
    grid_w = int((pc_range[3] - pc_range[0]) / resolution)
    grid_h = int((pc_range[4] - pc_range[1]) / resolution)

    # 将点云投影到 BEV 栅格
    x_idx = torch.floor((pc_f[0, :] - pc_range[0]) / resolution).to(torch.long)
    y_idx = torch.floor((pc_f[1, :] - pc_range[1]) / resolution).to(torch.long)

    # 过滤超出范围的点
    valid = (x_idx >= 0) & (x_idx < grid_w) & (y_idx >= 0) & (y_idx < grid_h)
    x_idx_v = x_idx[valid]
    y_idx_v = y_idx[valid]
    sel_indices = idx_after_z[valid]  # 映射回原始点索引

    # 创建 BEV 二值栅格
    bev_grid = torch.zeros((grid_h, grid_w), dtype=torch.uint8, device=device)
    bev_grid[y_idx_v, x_idx_v] = 1

    # CCL：使用 kornia（输出为 (H,W) 标签图）
    labels_2d = kornia.contrib.connected_components(
        bev_grid.unsqueeze(0).unsqueeze(0).float(), num_iterations=100
    ).squeeze(0).squeeze(0).to(torch.long)

    # 每个有效点对应的簇标签
    pt_labels = labels_2d[y_idx_v, x_idx_v]

    # 依据点计数过滤小簇，并生成簇索引列表
    unique = torch.unique(pt_labels)
    unique = unique[unique > 0]

    clusters = []
    for label_id in unique.tolist():
        mask_pts = (pt_labels == label_id)
        count = int(mask_pts.sum().item())
        if count >= min_points:
            clusters.append(sel_indices[mask_pts])

    if debug:
        # 创建标签数组：-1 表示噪声/背景，>0 表示簇 ID
        labels = torch.full((N,), -1, dtype=torch.long, device=device)
        for cluster_id, indices in enumerate(clusters, start=1):
            labels[indices] = cluster_id
        
        # 转换为 numpy
        x = pts_h[0, :].cpu().numpy()
        y = pts_h[1, :].cpu().numpy()
        z = pts_h[2, :].cpu().numpy()
        labels_np = labels.cpu().numpy()
        
        # 应用地面过滤（如果需要）
        if z_g is not None:
            mask = z >= z_g
            x, y, z, labels_np = x[mask], y[mask], z[mask], labels_np[mask]
        
        # 绘制
        plt.figure(figsize=(10, 10))
        
        # 噪声点（label = -1）用灰色
        noise_mask = labels_np == -1
        if np.any(noise_mask):
            plt.scatter(x[noise_mask], y[noise_mask], c='gray', s=1, alpha=0.3, label='Noise')
        
        # 随机打乱类别顺序与颜色映射
        n_clusters = len(clusters)
        if n_clusters > 0:
            rng = np.random.default_rng(1234)
            perm = rng.permutation(np.arange(1, n_clusters + 1))
            cmap = cm.get_cmap('tab20', n_clusters)
            cluster_to_color = {cid: cmap(i % n_clusters) for i, cid in enumerate(perm)}
            
            # 按随机顺序绘制各类别
            for cid in perm:
                cluster_mask = labels_np == cid
                if np.any(cluster_mask):
                    color = cluster_to_color[cid]
                    plt.scatter(x[cluster_mask], y[cluster_mask], c=[color], s=5, alpha=0.8, 
                              label=f'Cluster {cid}', edgecolors='none')
        
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.title(f'BEV Clustering ({n_clusters} clusters)')
        plt.axis('equal')
        plt.grid(True, alpha=0.3)
        plt.savefig('bev_ccl.png', dpi=150, bbox_inches='tight')
        plt.close()

    # print(f"CCL 聚类结果: {len(clusters)} 个类别")
    return clusters

def show_mask(mask, ax, random_color=False):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])

    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    h, w = mask.shape[-2:]
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)
    
def show_points(coords, labels, ax, marker_size=75, color='green'):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color=color, marker='*', s=marker_size, edgecolor='white', linewidth=0.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='white', marker='*', s=marker_size, edgecolor='white', linewidth=0.25)

def show_multi_points(coords, labels, ax, marker_size=75):
    colors = cm.get_cmap('hsv', labels.shape[0])
    for i, label in enumerate(labels):
        show_points(coords[i].cpu(), label.cpu(), ax, marker_size, colors(i))

def show_anns(anns):
    if len(anns) == 0:
        return
    sorted_anns = sorted(anns, key=(lambda x: x['area']), reverse=True)
    ax = plt.gca()
    ax.set_autoscale_on(False)

    img = np.ones((sorted_anns[0]['segmentation'].shape[0], sorted_anns[0]['segmentation'].shape[1], 4))
    img[:,:,3] = 0
    for ann in sorted_anns:
        m = ann['segmentation']
        color_mask = np.concatenate([np.random.random(3), [0.35]])
        img[m] = color_mask
    ax.imshow(img)

def show_logit(logits, ax, resize_to=None):
    """在图像上绘制 logits 热力图
    
    Args:
        logits: torch.Tensor 或 numpy.ndarray，shape (H, W)
        ax: matplotlib axis
        resize_to: 调整 logits 到指定大小，若为 None 则使用原始大小
    """
    if isinstance(logits, torch.Tensor):
        logits = logits.cpu().numpy()
    
    # 调整 logits 大小
    if resize_to is not None:
        from scipy.ndimage import zoom
        zoom_factors = (resize_to[1] / logits.shape[0], resize_to[1] / logits.shape[1])
        logits = zoom(logits, zoom_factors, order=1)  # 使用双线性插值
        logits = logits[:resize_to[0]]
    
    logits_normalized = 1 / (1 + np.exp(-logits))
    heatmap = cm.get_cmap('jet')(logits_normalized)  # (H, W, 4)
    heatmap[..., 3] = 0.5 * logits_normalized  # 调整透明度
    ax.imshow(heatmap)

def draw_clusters_on_image(img, uv_pixels, ax, s=5,cmap_name='tab20', seed=1234):
    """
    将已分好类的投影点在相机图像上用随机颜色显示：
    - uv_pixels: (M, 2) 投影到图像的像素坐标（只包含可见、有效的点）
    - labels:   (M,) 与 uv_pixels 对应的聚类标签；噪声为 -1
    - n_clusters: 聚类数量（标签范围 1..n）
    - cmap_name: 颜色映射名称（默认 tab20）
    - seed: 设置随机种子以复现实验（None 则每次颜色不同）
    """
    # 读取相机图像

    # 显示底图
    
    # 噪声点（label = -1）用灰色，小点显示
    n_clusters = len(uv_pixels)

    # 随机打乱类别顺序与颜色映射
    if n_clusters > 0:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(np.arange(1, n_clusters + 1))
        cmap = cm.get_cmap(cmap_name, max(n_clusters, 1))
        cluster_to_color = {cid: cmap(i % max(n_clusters, 1)) for i, cid in enumerate(perm)}
        
        # 按随机顺序绘制各类别
        for n, cid in enumerate(perm):
            uv = uv_pixels[n]['uv'].cpu().numpy()
            if uv.shape[0] == 0:
                continue
            color = cluster_to_color[cid]
            ax.scatter(uv[:, 0], uv[:, 1], c=[color], s=s, alpha=0.8, label=f'Cluster {cid}', edgecolors='none')
    
    # ax.show()

def save_logit(logits, images=None, save_path='logit_heatmap.png', points=None):
    """保存 logits 热力图（B 行 N 列拼接）
    
    Args:
        logits: torch.Tensor 或 numpy.ndarray，shape (B, N, H, W)
        save_path: 保存路径
    """
    if isinstance(logits, torch.Tensor):
        logits = logits.cpu().numpy()
    
    B, N, H, W = logits.shape
    
    # 创建子图 (B 行 N 列)
    fig, axes = plt.subplots(B, N, figsize=(N * 4, B * 3))
    
    # 确保 axes 是二维数组
    if B == 1 and N == 1:
        axes = np.array([[axes]])
    elif B == 1:
        axes = axes.reshape(1, -1)
    elif N == 1:
        axes = axes.reshape(-1, 1)
    
    for b in range(B):
        for n in range(N):
            ax = axes[b, n]
            
            # 归一化 logits
            logits_normalized = logits[b, n]
            # 显示背景图像（如果提供）
            if images is not None:
                # 获取图像并转换格式
                img = images[b, n]  # (H_img, W_img, 3)
                if isinstance(img, torch.Tensor):
                    img = img.cpu().numpy()
                # 转换为 (H, W, 3) 格式
                # img = np.transpose(img, (1, 2, 0))  # (H_img, W_img, 3)
                # 调整到 logits 的尺寸
                img_resized = cv2.resize(img, (704, 256))
                # 归一化到 [0, 1] 范围（如果需要）
                if img.max() > 1.0:
                    img = img / 255.0
                ax.imshow(img)
                # H_img, W_img = img.shape[:2]
            
            # logits_normalized = 1 / (1 + np.exp(-logits_bn))
            
            # 归一化 logits 并应用 colormap
            logits_normalized = logits[b, n]
            logits_normalized = cv2.resize(logits_normalized, (704, 256))
            cmap = cm.get_cmap('jet')
            heatmap = cmap(logits_normalized)  # (H, W, 4)
            
            # 设置透明度
            heatmap[:, :, 3] = 0.5 * logits_normalized  # 半透明叠加

            show_multi_points(points[n]['prompts'], torch.ones(points[n]['prompts'].shape[:2]), ax, marker_size=5)
            # draw_clusters_on_image(img_resized, points[n], ax=ax)
            # 显示热力图
            ax.imshow(heatmap)
            ax.axis('off')
            ax.set_title(f'Batch {b}, Cam {n}', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

sam_registry_mapping = {
    'SAM': sam_model_registry,
    'MobileSAM': mobile_sam_model_registry,
}

def register_sam_model(config):
    assert 'NAME' in config, "SAM config must contain 'NAME' key"
    assert config['NAME'] in sam_registry_mapping, f"Unsupported SAM model name: {config['NAME']}"
    sam_name = config['NAME']
    sam_model_type = config['SAM_MODEL_TYPE']
    sam_checkpoint = config['SAM_CHECKPOINT']
    sam_model = sam_registry_mapping[sam_name][sam_model_type](checkpoint=sam_checkpoint)
    return sam_model

class SegmentGenerater(object):
    def __init__(
        self,
        model_cfg,
        nusc_root=None,
        version='v1.0-trainval',
        is_show=False,
    ):
        self.point_cloud_range = model_cfg.get('POINT_CLOUD_RANGE', [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0])
        self.camera_channels = model_cfg.get('CAMERA_CHANNELS', ['CAM_FRONT'])
        self.num_point_features = model_cfg.get('NUM_POINT_FEATURES', 4)
        self.z_g = model_cfg.get('Z_GROUND', -1.5)
        self.resolution = model_cfg.get('RESOLUTION', 0.4)
        self.min_points = model_cfg.get('MIN_POINTS', 5)
        self.clustering_method = model_cfg.get('CLUSTERING_METHOD', 'kmeans')
        processor_configs = model_cfg.get('DATA_PROCESSOR', None)
        self.device = model_cfg.get('DEVICE', 'cuda')
        self.is_online = model_cfg.get('IS_ONLINE', False)
        self.is_show = is_show
        self.image_config = model_cfg['IMAGE_CONFIGS']
        self.debug = model_cfg.get('DEBUG', False)

        assert self.is_online or nusc_root is not None, "nusc_root must be provided for offline mode"
        if not self.is_online and nusc_root is not None:
            self.nusc = NuScenes(version=version, dataroot=nusc_root, verbose=False)

        # DataProcessor 初始化
        self.proj_mats = None  # 存储投影矩阵的占位符
        self.aug_mats = None  # 存储图像增强矩阵的占位符

        # Load SAM model
        self.sam = register_sam_model(model_cfg['SAM_CONFIG'])
        self.sam.to(device=self.device)
        self.sam.eval()
        self.step = model_cfg['SAM_CONFIG'].get('STEP', 6)

        for param in self.sam.parameters():
            param.requires_grad = False

        self.resize_transform = ResizeLongestSide(self.sam.image_encoder.img_size)
        # self.predictor = SamPredictor(self.sam_model)

        # Initialize DataProcessor for data loading and calibration
        if processor_configs is not None:
            self.data_processor = DataProcessor(
                processor_configs=processor_configs,
                point_cloud_range=np.array(self.point_cloud_range, dtype=np.float32),
                training=False,  # Inference mode
                num_point_features=self.num_point_features
            )
            print(f"DataProcessor initialized with {len(self.data_processor.data_processor_queue)} processors")
        else:
            self.data_processor = None
            print("No DataProcessor config provided, skipping data processor initialization")

    def __len__(self):
        assert not self.is_online, "SemanticMiner __len__ is only for offline mode"
        return len(self.nusc.sample)

    def __getitem__(self, idx):
        assert not self.is_online, "SemanticMiner __getitem__ is only for offline mode"
        # load data from nuScenes
        sample_token = self.nusc.sample[idx]['token']
        lidar_points, lidar_data = self.get_lidar_points(sample_token)  # Nx4
        images = {}
        cam_datas = {}
        for camera_name in self.camera_channels:
            image, cam_data = self.get_camera_image(sample_token, camera_name)
            images[camera_name] = image
            cam_datas[camera_name] = cam_data

        self.build_lidar2images_matrix(lidar_data, cam_datas)
        batched_input, _ = self.prepara_sam_input(lidar_points, images)
        

        with torch.no_grad():
            batched_output = self.split_sam_forward(batched_input)

        if not self.is_show:
            return batched_output
        else:
            batched_output = [
                dict(
                    masks=batched_output[i]['masks'].detach().cpu(),  # torch.Tensor (m_cluster, H, W)
                    iou_predictions=batched_output[i]['iou_predictions'].detach().cpu(),  # torch.Tensor (m_cluster,)
                    low_res_logits=batched_output[i]['low_res_logits'].detach().cpu(),  # torch.Tensor (m_cluster, H_f, W_f)
                )
                for i in range(len(batched_output))
            ]
            return images, batched_output  # List[Dict[torch.Tensor]] (m_cluster, H, W)

    def split_sam_forward(self, batched_input):
        """
        分块执行 SAM 前向推理，减少显存占用
        """
        total = len(batched_input)
        if self.step >= total:
            return self.sam(batched_input, multimask_output=False)
        batched_output = []
        for i in range(0, total, self.step):
            end = min(i + self.step, total)
            with torch.no_grad():
                output = self.sam(batched_input[i:end], multimask_output=False)
                batched_output.extend(output)
                # torch.cuda.empty_cache()
        return batched_output


    def get_lidar_points(self, sample_token):
        sample = self.nusc.get('sample', sample_token)
        lidar_data = self.nusc.get('sample_data', sample['data']['LIDAR_TOP'])
        lidar_path = os.path.join(self.nusc.dataroot, lidar_data['filename'])
        pc = LidarPointCloud.from_file(lidar_path)
        pts = torch.from_numpy(pc.points[:3, :]).to(self.device)
        ones = torch.ones((1, pts.shape[1]), dtype=torch.float, device=self.device)
        pts_h = torch.cat([pts, ones], dim=0)  # (4, N)
        return pts_h, lidar_data # torch.Tensor (4, N)

    def get_camera_image(self, sample_token, camera_name='CAM_FRONT'):
        sample = self.nusc.get('sample', sample_token)
        cam_data = self.nusc.get('sample_data', sample['data'][camera_name])
        cam_path = os.path.join(self.nusc.dataroot, cam_data['filename'])
        image = cv2.imread(cam_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image, cam_data

    def build_lidar2images_matrix(self, lidar_data, cam_datas, only_return_proj_matrix=True):
        """构建从 LIDAR 坐标到相机像素坐标的 3x4 投影矩阵 P
        
        Args:
            nusc: NuScenes 数据库实例
            lidar_data: LIDAR sample_data 字典
            cam_datas: 相机数据字典 {camera_channel: cam_data}
        
        Returns:
            投影矩阵字典 {camera_channel: (P, T_lidar2cam, K)}
        """
        cs_lidar = self.nusc.get('calibrated_sensor', lidar_data['calibrated_sensor_token'])
        ep_lidar = self.nusc.get('ego_pose', lidar_data['ego_pose_token'])

        # 传感器->ego, ego->global
        T_lidar_se = se3_from_quat_trans(cs_lidar['rotation'], cs_lidar['translation'])
        T_lidar_eg = se3_from_quat_trans(ep_lidar['rotation'], ep_lidar['translation'])

        # LIDAR -> global
        T_lidar2global = T_lidar_eg @ T_lidar_se
        
        self.proj_mats = {}
        # 对每个相机计算投影矩阵
        for camera_channel in self.camera_channels:
            sd_cam = cam_datas[camera_channel]
            cs_cam = self.nusc.get('calibrated_sensor', sd_cam['calibrated_sensor_token'])
            ep_cam = self.nusc.get('ego_pose', sd_cam['ego_pose_token'])

            T_cam_se = se3_from_quat_trans(cs_cam['rotation'], cs_cam['translation'])
            T_cam_eg = se3_from_quat_trans(ep_cam['rotation'], ep_cam['translation'])

            # global -> camera ego -> camera sensor
            T_global2cam_eg = np.linalg.inv(T_cam_eg)
            T_cam_eg2cam = np.linalg.inv(T_cam_se)

            # LIDAR -> camera 4x4
            T_lidar2cam = T_cam_eg2cam @ T_global2cam_eg @ T_lidar2global

            # 相机内参 3x3
            K = np.array(cs_cam['camera_intrinsic'], dtype=np.float64)

            # 投影矩阵 P (3x4)
            P = K @ T_lidar2cam[:3, :]
            if only_return_proj_matrix:
                self.proj_mats[camera_channel] = P
            else:
                self.proj_mats[camera_channel] = (P, T_lidar2cam, K)
        
        # return projection_matrices

    def project_points(self, pts_h, clusters, device='cuda'):
        """
        仅对指定 clusters 的点进行投影，输出也按 cluster 分开（纯 torch 实现）。

        Args:
            pts_h: 点云 (4, N)，torch.Tensor 或 numpy.ndarray，齐次坐标
            proj_mats:
                - 单相机：(3, 4) numpy 数组或 torch.Tensor
                - 多相机：(num_cameras, 3, 4) numpy 数组/torch.Tensor 或 {camera: (3,4)}
            clusters: list[torch.Tensor 或 list[int]]，每个元素为该簇的原始点索引
            img_w / img_h:
                - 单值（所有相机同尺寸）或 dict/list（多相机分别的尺寸）
            device: torch device

        Returns:
            单相机：list[(uv, z, mask)]，长度 = n_clusters，mask 长度等于该簇点数
            多相机：{camera: list[{'uv': (K,2), 'z': (K,), 'mask': (M,)}]}
                    列表顺序与 clusters 对齐，K 为该簇落在视野内的点数，M 为簇点数
        """
        
        # 投影矩阵转 torch tensor
        if isinstance(self.proj_mats, dict):
            proj_list = []
            for camera_channel in self.camera_channels:
                if isinstance(self.proj_mats[camera_channel], torch.Tensor):
                    proj_list.append(self.proj_mats[camera_channel].to(device).float())
                else:
                    proj_list.append(torch.from_numpy(self.proj_mats[camera_channel]).to(device).float())
            self.proj_mats = torch.stack(proj_list)  # (num_cameras, 3, 4)
        else:
            if isinstance(self.proj_mats, torch.Tensor):
                self.proj_mats = self.proj_mats.to(device).float()
            else:
                self.proj_mats = torch.from_numpy(self.proj_mats).to(device).float()

        img_h_t, img_w_t = self.image_config.get('FINAL_DIM', [900, 1600])  # 单值或列表/字典

        # 单相机
        if self.proj_mats.ndim == 2:
            outputs = []
            for idx in clusters:
                pts = pts_h[:, idx]  # (4, M)
                uvw = self.proj_mats @ pts  # (3, M)
                z = uvw[2, :]
                valid = z > 0
                z_safe = torch.clamp(z, min=1e-6)
                uv = uvw[:2, :] / z_safe.unsqueeze(0)
                u, v = uv[0, :], uv[1, :]
                in_img = (u >= 0) & (u < img_w_t) & (v >= 0) & (v < img_h_t)
                mask = valid & in_img  # (M,)
                
                uv_valid = torch.stack([u[mask], v[mask]], dim=1)
                z_valid = z[mask]
                outputs.append((uv_valid, z_valid, mask))
            return outputs

        # 多相机
        num_cameras = self.proj_mats.shape[0]
        # results = {self.camera_channels[i]: [] for i in range(num_cameras)}
        results = [[] for _ in range(num_cameras)]

        for idx in clusters:
            pts = pts_h[:, idx]  # (4, M)
            M = pts.shape[1]
            if pts.shape[0] == 3:
                ones = torch.ones((1, M), dtype=pts.dtype, device=device)
                pts = torch.cat([pts, ones], dim=0)  # (4, M)
            
            # 批量矩阵乘法：(num_cameras, 3, 4) @ (4, M) = (num_cameras, 3, M)
            # uvw = torch.einsum('cij,jm->cim', proj_mats, pts)  # (num_cameras, 3, M)
            uvw = torch.matmul(self.proj_mats, pts)  # (num_cameras, 3, M)
            z = uvw[:, 2, :]  # (num_cameras, M)
            valid = z > 1.2
            z_safe = torch.clamp(z, min=1e-6)
            uv = uvw[:, :2, :] / z_safe.unsqueeze(1)

            if hasattr(self, 'aug_mats') and self.aug_mats is not None:
                # 应用图像增强矩阵矫正 uv 坐标
                uv_homogeneous = torch.cat([
                    uv,  # (num_cameras, 2, M)
                    torch.ones((num_cameras, 1, M), dtype=uv.dtype, device=device),  # z=1
                    torch.ones((num_cameras, 1, M), dtype=uv.dtype, device=device)   # w=1
                ], dim=1)  # (num_cameras, 4, M)
                
                # 应用增强矩阵: (num_cameras, 4, 4) @ (num_cameras, 4, M)
                uv_aug = torch.matmul(self.aug_mats, uv_homogeneous)  # (num_cameras, 4, M)
                uv_aug = uv_aug[:, :2, :] / uv_aug[:, 3:4, :]  # 齐次坐标归一化 (num_cameras, 2, M)
                
                uv = uv_aug

            u = uv[:, 0, :]
            v = uv[:, 1, :]

            if isinstance(img_w_t, (int, float)):
                in_img_u = (u >= 0) & (u < img_w_t)
                in_img_v = (v >= 0) & (v < img_h_t)
            else:
                in_img_u = (u >= 0) & (u < img_w_t.view(-1, 1))
                in_img_v = (v >= 0) & (v < img_h_t.view(-1, 1))
            in_img = in_img_u & in_img_v
            mask = valid & in_img  # (num_cameras, M)

            for i in range(num_cameras):
                m = mask[i]
                uv_i = torch.stack([u[i, m], v[i, m]], dim=1)  # (K, 2)
                z_i = z[i, m]
                results[i].append({
                    'uv': uv_i,
                    'z': z_i,
                    'mask': m
                })

        return results

    def get_point_prompt(self, pts_h):
        clusters = bev_ccl_clustering(pts_h, z_g=self.z_g, resolution=self.resolution, min_points=self.min_points, device=self.device, debug=self.debug)
        n_cluster = len(clusters)

        proj_pts = self.project_points(pts_h, clusters)
        if self.debug:
            self.proj_pts = proj_pts  # for debug
        out = []

        for n, camera_name in enumerate(self.camera_channels):
            prompts = []
            valid_clusters = []
            for res in proj_pts[n]:
                prompt = select_points(res['uv'], k=self.min_points, method=self.clustering_method, device=self.device)  # (k, 2) 或 None
                if prompt is not None:
                    valid_clusters.append(True)
                    prompts.append(prompt.unsqueeze(0))  # (1, n_prompt, 2)
                else:
                    valid_clusters.append(False)
            if len(prompts) == 0:
                prompts = torch.zeros((0, self.min_points, 2), device=self.device)
            else:
                prompts = torch.cat(prompts, dim=0)  # (m_cluster, n_prompt, 2)
            out.append(dict(prompts=prompts, valid_clusters=valid_clusters))
        return out, n_cluster

    def prepare_image(self, image, transform):
        image = transform.apply_image(image.cpu().numpy().astype(np.uint8))  # 输入必须是numpy (H, W, 3),因为torchvision对numpy.array与torch.Tensor的处理不一样
        image = torch.as_tensor(image, device=self.device) 
        return image.permute(2, 0, 1).contiguous()

    def prepara_sam_input(self, pts_h, images):
        """
        准备 SAM 输入
        """
        batched_input = []

        # proj_mats = self.build_lidar2images_matrix(nusc, lidar_data, cam_datas, camera_channels)
        prompts, n_cluster = self.get_point_prompt(pts_h)
        m_cluster = []
        if self.debug:
            self.prompts = prompts  # for debug
        
        for n, camera_channel in enumerate(self.camera_channels):
            batched_input.append(
                dict(
                    image=self.prepare_image(images[n], self.resize_transform),  # torch.Tensor(3, H, W)
                    point_coords=self.resize_transform.apply_coords_torch(prompts[n]['prompts'], images[n].shape[:2]),  # torch.Tensor(m_cluster, n_prompt, 2)
                    point_labels=torch.ones(prompts[n]['prompts'].shape[:2]).long(),  # torch.Tensor(m_cluster, n_prompt)
                    original_size=images[n].shape[:2],
                )
            )
            m_cluster.append(prompts[n]['prompts'].shape[0])
        return batched_input, m_cluster
        

class SemanticMiner(nn.Module):
    def __init__(
        self,
        model_cfg,
    ):
        super().__init__()
        dim = model_cfg.pop('DIM', 256)
        hidden_dim = model_cfg.pop('HIDDEN_DIM', 128)
        self.fg_thrd = model_cfg.get('FG_THRESHOLD', 0.1)
        self.miner = SegmentGenerater(model_cfg=model_cfg)
        # self.disentangler = nn.Sequential(
        #     nn.Linear(dim, hidden_dim),
        #     nn.BatchNorm1d(hidden_dim),
        #     nn.ReLU(),
        #     nn.Dropout(0.1),
        #     nn.Linear(hidden_dim, 1),
        #     nn.Sigmoid(),
        # )
        if self.training:
            alpha = model_cfg.LOSS_CONFIG.get('ALPHA', 0.25)
            self.loss_contrastive = [
                sim_min_loss.SimMaxLoss(metric='cos', alpha=alpha),
                sim_min_loss.SimMinLoss(metric='cos'),
                sim_min_loss.SimMaxLoss(metric='cos', alpha=alpha),
            ]

    def masked_aggregate(self, masks, image_feats):
        """
        使用掩码对图像特征进行加权聚合(单张)

        Args:
            masks: torch.Tensor (m_cluster, H, W) torch.bool
            image_features: torch.Tensor (C, H_f, W_f)

        Returns:
            aggregated_features: torch.Tensor (m_cluster, C)
        """
        m_cluster, H, W = masks.shape
        C, H_f, W_f = image_feats.shape

        # 调整掩码大小以匹配特征图尺寸,但是mask是二值掩,插值会出现严重锯齿
        masks_resized = F.interpolate(
            masks.unsqueeze(1), size=(H_f, W_f), mode='bilinear', align_corners=False
        ).squeeze(1)  # (m_cluster, H_f, W_f)

        # 归一化掩码
        masks_sum = masks_resized.view(m_cluster, -1).sum(dim=1, keepdim=True) + 1e-6  # (m_cluster, 1)

        # 加权聚合
        aggregated_features = torch.einsum('mhw,chw->mc', masks_resized, image_feats) / masks_sum  # (m_cluster, C)
        return aggregated_features
    
    def crop_logits(self, logits, out_size):
        """
        裁剪 logits 以匹配原始图像尺寸

        Args:
            logits: torch.Tensor (m_cluster, 1, 256, 256)
            out_size: (H_f, W_f)

        Returns:
            cropped_logits: torch.Tensor (m_cluster, 1, H_f, W_f)
        """
        H_f, W_f = out_size
        assert W_f >= H_f, "当前仅支持宽度大于高度的情况"
        logits_resized = F.interpolate(
            logits[:, -1:], size=(W_f, W_f), mode='bilinear', align_corners=False
        ).squeeze(1)  # (m_cluster, W_f, W_f)
        logits_resized = logits_resized[:, :H_f]  # (m_cluster, H_f, W_f)

        return logits_resized
    
    def logits_aggregate(self, logits, image_feats, ratio=1.0):
        """
        使用掩码对图像特征进行加权聚合(单张)

        Args:
            logits: torch.Tensor (m_cluster, 1, 256, 256)  torch.float64
            image_features: torch.Tensor (C, H_f, W_f)

        Returns:
            aggregated_features: torch.Tensor (m_cluster, C)
        """
        _, H_f, W_f = image_feats.shape

        logits_resized = self.crop_logits(logits, (H_f, W_f))

        logits_resized = torch.sigmoid(logits_resized / ratio)  # TODO: 这里还可以再对logits的值进行过滤,比如只保留大于某个阈值的部分,避免占大多数的背景特征累积削弱前景

        logits_bg = 1 - logits_resized.max(dim=0).values  # (H_f, W_f)

        logits_sum = logits_resized.view(logits.shape[0], -1).sum(dim=1, keepdim=True) + 1e-6  # (m_cluster, 1)

        aggregated_feats = torch.einsum('mhw,chw->mc', logits_resized, image_feats) / logits_sum  # (m_cluster, C)
        bg_feats = torch.einsum('hw,chw->c', logits_bg, image_feats) / (logits_bg.sum() + 1e-6)  # (C,) 背景特征,用来做负样本
        return aggregated_feats, logits_resized, bg_feats.unsqueeze(0)  # (1, C)

    def disentangler(self, mask_feats, bg_feats, method='similarity'):
        """
        前景特征与背景特征解耦，得到前景权重

        Args:
            mask_feats: torch.Tensor (n_cluster, C)
            bg_feats: torch.Tensor (B*N_cam, C)

        Returns:
            fg_weighted: torch.Tensor (n_cluster, 1)
        """
        if method == 'similarity':
            # 计算前景与背景的相似度
            sim_matrix = F.cosine_similarity(
                mask_feats.unsqueeze(1),  # (n_cluster, 1, C)
                bg_feats.unsqueeze(0),    # (1, B*N_cam, C)
                dim=-1
            )  # (n_cluster, B*N_cam)

            # sim_bg = sim_matrix.max(dim=1).values  # (n_cluster, )
            sim_bg = sim_matrix.mean(dim=1)  # (n_cluster, )

            # 使用 sigmoid 将相似度映射到 [0, 1] 作为前景权重
            fg_weighted = 1 - torch.sigmoid(sim_bg)  # (n_cluster, )
        elif method == 'l2_distance':
            # 计算前景与背景的 L2 距离
            dist_matrix = torch.cdist(mask_feats, bg_feats, p=2)  # (n_cluster, B*N_cam)

            dist_bg = dist_matrix.min(dim=1).values  # (n_cluster, )

            # 使用 sigmoid 将距离映射到 [0, 1] 作为前景权重
            fg_weighted = torch.sigmoid(dist_bg)  # (n_cluster, )
        else:
            raise ValueError(f"Unsupported disentangler method: {method}")

        return fg_weighted  # (n_cluster, 1)

    def loss(self, mask_feats, labels, bg_feats):
        """
        计算损失

        Args:
            mask_feats: torch.Tensor (n_cluster, C)
            labels: torch.Tensor (n_cluster, 1)

        Returns:
            loss: torch.Tensor
        """
        fg_feats = mask_feats[labels]
        bg_feats = torch.cat([bg_feats, mask_feats[~labels]])  # 将背景特征也加入负样本中


        loss_pos_fg = self.loss_contrastive[0](fg_feats)
        loss_neg = self.loss_contrastive[1](fg_feats, bg_feats)
        loss_pos_bg = self.loss_contrastive[2](bg_feats)

        loss = loss_pos_fg + loss_pos_bg + loss_neg
        return loss


    def forward(self, input_dict):
        """
        Args:
            input_dict: {
                'points': torch.Tensor (B, N, 4)
                'images': {
                    camera_channel: torch.Tensor (B, 3, H, W)
        """
        masks = []
        masks_feats = []
        bg_feats = []
        # n_cluster = []
        cluster_indices = []
        B, N_cam, C, H, W = input_dict['auged_img'].shape
        current_points = input_dict['points']
        current_points = current_points[current_points[:, -1] == 0, :-2]  # 仅使用时间戳为0的点
        logits_list = []  # 存储每个 batch 的 logits
        for b in range(B):
            batch_mask = current_points[:, 0] == b
            pts_h = current_points[batch_mask, 1:].T  # (3, N)
            images = input_dict['auged_img'][b]  # (N_cam, H, W, 3)
            # images = input_dict['auged_img'][b].permute(0, 3, 1, 2)  # (N_cam, 3, H, W)
            self.miner.proj_mats = input_dict["lidar2image_aug"][b]
            self.miner.aug_mats = input_dict["img_aug_matrix"][b]
            batched_input, m_cluster = self.miner.prepara_sam_input(pts_h, images)

            with torch.no_grad():
                output = self.miner.split_sam_forward(batched_input)
            masks.extend([out['masks'].detach() for out in output])  # List[torch.Tensor (m_cluster, H, W)]
            for n, out in enumerate(output):
                cluster_feats, logits, bg_feat = self.logits_aggregate(out['low_res_logits'].detach(), input_dict['image_fpn'][0][b* N_cam + n])  # (m_cluster, C)
                masks_feats.append(cluster_feats)  # List[torch.Tensor (m_cluster, C)]
                bg_feats.append(bg_feat)  # List[torch.Tensor (1, C)]
                logits_list.extend(logits)  # List[torch.Tensor (H_f, W_f)]
                cluster_indices.extend([[b, n]] * m_cluster[n])  # List[[int]]
            # n_cluster.append(m_cluster)

        masks = torch.cat(masks, dim=0)  # (n_cluster, H, W)
        masks_feats = torch.cat(masks_feats, dim=0)  # (n_cluster, C)
        bg_feats = torch.cat(bg_feats, dim=0)  # (B*N_cam, C)
        logits_list = torch.stack(logits_list, dim=0)  # (n_cluster, H_f, W_f)
        cluster_indices = torch.tensor(cluster_indices, device=masks_feats.device)  # (n_cluster, 2)


        # 构建前景 logits
        logits_max = []
        fg_weighted = torch.zeros((masks_feats.shape[0],), device=masks_feats.device, dtype=torch.bool)
        logits_max = torch.zeros((B, N_cam, logits_list.shape[1], logits_list.shape[2]), device=masks_feats.device)
        for b in range(B):
            batch_mask = cluster_indices[:, 0] == b
            fg_weighted[batch_mask] = self.disentangler(masks_feats[batch_mask], bg_feats[b]) > self.fg_thrd # 分别对每个batch计算前景权重 (m_cluster_b, )
            # labels_b = fg_weighted[batch_mask]
            # logits_b = logits_list[batch_mask]  # List[torch.Tensor (H_f, W_f)]
            # fg_logits_b = logits_b * labels_b.view(-1, 1, 1)  # (N_cam & m_cluster, H_f, W_f)
            for n in range(N_cam):
                cam_mask = (cluster_indices[:, 1] == n) & batch_mask
                if cam_mask.sum() == 0:
                    # 当前相机没有有效的 cluster
                    continue
                
                # 获取当前图片的 cluster 标签和 logits
                cam_labels = fg_weighted[cam_mask]  # (m_cluster,)
                cam_logits = logits_list[cam_mask]  # (m_cluster, H_f, W_f)
                
                if not cam_labels.any():
                    continue
                # 仅保留前景 logits，取 max
                fg_logits = cam_logits[cam_labels]  # (fg_count, H_f, W_f)
                # fg_logits = cam_logits * cam_labels.view(-1, 1, 1)  # (m_cluster, H_f, W_f)
                aggregated = fg_logits.max(dim=0).values  # (H_f, W_f)
                
                logits_max[b, n] = aggregated
                # start_idx = end_idx
                           
        input_dict['logits'] = logits_max  # torch.Tensor (B, N_cam, H_f, W_f)
        # input_dict['masks'] = masks  # List[torch.Tensor (n_cluster, H, W)]]
        # input_dict['masks_feats'] = masks_feats  # List[torch.Tensor (n_cluster, C)]]
        # input_dict['masks_labels'] = labels  # List[torch.Tensor (n_cluster, )]]
        # input_dict['n_cluster'] = n_cluster  # List[List[int]]

        if self.miner.debug:
            save_logit(input_dict['logits'].cpu().numpy(), input_dict['auged_img'], points=self.miner.prompts)
        # save_logit(input_dict['logits'].cpu().numpy(), input_dict['auged_img'], points=self.miner.proj_pts)
        
        if self.training:
            # labels = fg_weighted >= self.fg_thrd  # (n_cluster, )
            labels = fg_weighted  # (n_cluster, )
            loss_contrastive = self.loss(masks_feats, labels, bg_feats)
            input_dict['loss_contrastive'] = loss_contrastive
        return input_dict
    


if __name__ == '__main__':
    # 测试 SemanticMiner 类
    sam_configs = {
        'NAME': 'SAM',
        'SAM_MODEL_TYPE': 'vit_h',
        'SAM_CHECKPOINT': '/workspace/MambaFusion/ckpts/sam_vit_h_4b8939.pth',
        'STEP': 3,
    }
    # sam_configs = {
    #     'NAME': 'MobileSAM',
    #     'SAM_MODEL_TYPE': 'vit_t',
    #     'SAM_CHECKPOINT': '/workspace/MambaFusion/ckpts/mobile_sam_vit_t.pt',
    #     'STEP': 6,
    # }
    camera_channels = ['CAM_FRONT', 'CAM_FRONT_LEFT', 'CAM_FRONT_RIGHT', 'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT']
    configs = {
        'SAM_CONFIG': sam_configs,
        'POINT_CLOUD_RANGE': [-54.0, -54.0, -5.0, 54.0, 54.0, 3.0],
        'CAMERA_CHANNELS': camera_channels,
        'IMAGE_CONFIGS': {
            'FINAL_DIM': [256,704],
            'RESIZE_LIM': [0.48, 0.48],
        },
        'NUM_POINT_FEATURES': 4,
        'Z_GROUND': -1.5,
        'RESOLUTION': 0.4,
        'MIN_POINTS': 5,
        'CLUSTERING_METHOD': 'kmeans',
        'DEVICE': 'cuda',
        'IS_ONLINE': False,
    }
    nusc_root = '/workspace/MambaFusion/data/nuscenes/v1.0-trainval'  # 修改为你的 nuScenes 数据集路径
    out_root = '/workspace/MambaFusion/data/sam_semantic_miner'  # 输出路径
    os.makedirs(out_root, exist_ok=True)
    miner = SegmentGenerater(configs, nusc_root)

    print(f"SemanticMiner initialized with {len(miner)} samples")

    # 测试获取第一个样本的掩码
    idx = 0
    output = miner[idx]
    masks = {}
    logits = {}

    for c, camera_channel in enumerate(camera_channels):
        masks[camera_channel] = output[c]['masks']  # torch.Tensor (m_cluster, H, W)
        logits[camera_channel] = output[c]['low_res_logits']  # torch.Tensor (m_cluster, H_f, W_f)
    torch.save(masks, os.path.join(out_root, f'{idx}_masks.pth'))
    torch.save(logits, os.path.join(out_root, f'{idx}_logits.pth'))