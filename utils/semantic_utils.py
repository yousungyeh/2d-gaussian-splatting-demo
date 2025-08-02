import torch
import numpy as np
from PIL import Image
import os

def load_semantic_mask(semantic_path, num_classes, image_width, image_height):
    """
    加載語義掩碼
    Args:
        semantic_path: 語義標籤文件路徑
        num_classes: 語義類別數量
        image_width: 圖像寬度
        image_height: 圖像高度
    Returns:
        semantic_mask: (num_classes, H, W) one-hot編碼的語義掩碼
    """
    if not os.path.exists(semantic_path):
        return None
    
    # 讀取語義標籤圖像
    semantic_img = Image.open(semantic_path)
    semantic_img = semantic_img.resize((image_width, image_height), Image.NEAREST)
    semantic_array = np.array(semantic_img)
    
    # 如果是彩色圖像，轉換為類別索引
    if len(semantic_array.shape) == 3:
        # 假設使用顏色編碼，需要將顏色映射到類別索引
        semantic_array = rgb_to_class_index(semantic_array)
    
    # 轉換為one-hot編碼
    semantic_mask = np.zeros((num_classes, image_height, image_width), dtype=np.float32)
    for class_idx in range(num_classes):
        semantic_mask[class_idx] = (semantic_array == class_idx).astype(np.float32)
    
    return torch.from_numpy(semantic_mask)

def rgb_to_class_index(rgb_array):
    """
    將RGB顏色映射到類別索引
    這裡需要根據具體的顏色編碼方案來實現
    """
    # 示例實現：簡單的顏色到類別的映射
    class_map = {
        (0, 0, 0): 0,      # 黑色 -> 背景
        (255, 0, 0): 1,    # 紅色 -> 類別1
        (0, 255, 0): 2,    # 綠色 -> 類別2
        (0, 0, 255): 3,    # 藍色 -> 類別3
        # 添加更多顏色映射...
    }
    
    height, width = rgb_array.shape[:2]
    class_array = np.zeros((height, width), dtype=np.int32)
    
    for (r, g, b), class_idx in class_map.items():
        mask = (rgb_array[:, :, 0] == r) & (rgb_array[:, :, 1] == g) & (rgb_array[:, :, 2] == b)
        class_array[mask] = class_idx
    
    return class_array

def create_semantic_supervision(gaussians, viewpoint_camera, semantic_mask):
    """
    為Gaussian點創建語義監督信號
    Args:
        gaussians: GaussianModel實例
        viewpoint_camera: 相機視角
        semantic_mask: 語義掩碼 (num_classes, H, W)
    Returns:
        point_semantics: 每個Gaussian點的語義標籤
    """
    if semantic_mask is None:
        return None
    
    # 將3D點投影到2D圖像平面
    points_3d = gaussians.get_xyz
    
    # 投影到相機座標系
    world_view_transform = viewpoint_camera.world_view_transform
    points_camera = torch.matmul(points_3d, world_view_transform[:3, :3].T) + world_view_transform[3, :3]
    
    # 投影到圖像平面
    proj_matrix = viewpoint_camera.projection_matrix
    points_proj = torch.matmul(points_camera, proj_matrix[:3, :3].T) + proj_matrix[3, :3]
    
    # NDC座標轉像素座標
    points_ndc = points_proj[:, :2] / points_proj[:, 2:3]
    points_pixel = torch.zeros_like(points_ndc)
    points_pixel[:, 0] = (points_ndc[:, 0] + 1.0) * 0.5 * viewpoint_camera.image_width
    points_pixel[:, 1] = (points_ndc[:, 1] + 1.0) * 0.5 * viewpoint_camera.image_height
    
    # 採樣語義標籤
    points_pixel = points_pixel.round().long()
    valid_mask = (
        (points_pixel[:, 0] >= 0) & (points_pixel[:, 0] < viewpoint_camera.image_width) &
        (points_pixel[:, 1] >= 0) & (points_pixel[:, 1] < viewpoint_camera.image_height)
    )
    
    point_semantics = torch.zeros((points_3d.shape[0], semantic_mask.shape[0]), device=points_3d.device)
    
    if valid_mask.any():
        valid_pixels = points_pixel[valid_mask]
        sampled_semantics = semantic_mask[:, valid_pixels[:, 1], valid_pixels[:, 0]].T
        point_semantics[valid_mask] = sampled_semantics
    
    return point_semantics