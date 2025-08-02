#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use 
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import torch
import math
from diff_surfel_rasterization import GaussianRasterizationSettings, GaussianRasterizer
from scene.gaussian_model import GaussianModel
from utils.sh_utils import eval_sh
from utils.point_utils import depth_to_normal

def render(viewpoint_camera, pc : GaussianModel, pipe, bg_color : torch.Tensor, scaling_modifier = 1.0, override_color = None, render_semantic = False):
    """
    Render the scene. 
    
    Background tensor (bg_color) must be on GPU!
    """
 
    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass

    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=False,
        # pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        # currently don't support normal consistency loss if use precomputed covariance
        splat2world = pc.get_covariance(scaling_modifier)
        W, H = viewpoint_camera.image_width, viewpoint_camera.image_height
        near, far = viewpoint_camera.znear, viewpoint_camera.zfar
        ndc2pix = torch.tensor([
            [W / 2, 0, 0, (W-1) / 2],
            [0, H / 2, 0, (H-1) / 2],
            [0, 0, far-near, near],
            [0, 0, 0, 1]]).float().cuda().T
        world2pix =  viewpoint_camera.full_proj_transform @ ndc2pix
        cov3D_precomp = (splat2world[:, [0,1,3]] @ world2pix[:,[0,1,3]]).permute(0,2,1).reshape(-1, 9) # column major
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation
    
    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    pipe.convert_SHs_python = False
    shs = None
    colors_precomp = None
    
    # 語義渲染模式
    if render_semantic and pc.get_semantic_features is not None:
        # 使用語義特徵作為顏色（可視化）
        semantic_probs = pc.get_semantic_features
        # 將語義概率轉換為RGB顏色（使用colormap或預定義顏色）
        colors_precomp = semantic_to_color(semantic_probs)
    elif override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree+1)**2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp/dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color
    
    rendered_image, radii, allmap = rasterizer(
        means3D = means3D,
        means2D = means2D,
        shs = shs,
        colors_precomp = colors_precomp,
        opacities = opacity,
        scales = scales,
        rotations = rotations,
        cov3D_precomp = cov3D_precomp
    )
    
    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    rets =  {"render": rendered_image,
            "viewspace_points": means2D,
            "visibility_filter" : radii > 0,
            "radii": radii,
    }


    # additional regularizations
    render_alpha = allmap[1:2]

    # get normal map
    # transform normal from view space to world space
    render_normal = allmap[2:5]
    render_normal = (render_normal.permute(1,2,0) @ (viewpoint_camera.world_view_transform[:3,:3].T)).permute(2,0,1)
    
    # get median depth map
    render_depth_median = allmap[5:6]
    render_depth_median = torch.nan_to_num(render_depth_median, 0, 0)

    # get expected depth map
    render_depth_expected = allmap[0:1]
    render_depth_expected = (render_depth_expected / render_alpha)
    render_depth_expected = torch.nan_to_num(render_depth_expected, 0, 0)
    
    # get depth distortion map
    render_dist = allmap[6:7]

    # psedo surface attributes
    # surf depth is either median or expected by setting depth_ratio to 1 or 0
    # for bounded scene, use median depth, i.e., depth_ratio = 1; 
    # for unbounded scene, use expected depth, i.e., depth_ration = 0, to reduce disk anliasing.
    surf_depth = render_depth_expected * (1-pipe.depth_ratio) + (pipe.depth_ratio) * render_depth_median
    
    # assume the depth points form the 'surface' and generate psudo surface normal for regularizations.
    surf_normal = depth_to_normal(viewpoint_camera, surf_depth)
    surf_normal = surf_normal.permute(2,0,1)
    # remember to multiply with accum_alpha since render_normal is unnormalized.
    surf_normal = surf_normal * (render_alpha).detach()


    rets.update({
            'rend_alpha': render_alpha,
            'rend_normal': render_normal,
            'rend_dist': render_dist,
            'surf_depth': surf_depth,
            'surf_normal': surf_normal,
    })

    return rets

def semantic_to_color(semantic_probs):
    """
    將語義概率轉換為RGB顏色用於可視化
    Args:
        semantic_probs: (N, num_classes) 語義概率
    Returns:
        colors: (N, 3) RGB顏色
    """
    num_classes = semantic_probs.shape[1]
    
    # 預定義顏色映射表（可以根據需要修改）
    color_palette = torch.tensor([
        [1.0, 0.0, 0.0],  # 紅色
        [0.0, 1.0, 0.0],  # 綠色
        [0.0, 0.0, 1.0],  # 藍色
        [1.0, 1.0, 0.0],  # 黃色
        [1.0, 0.0, 1.0],  # 品紅
        [0.0, 1.0, 1.0],  # 青色
        [0.5, 0.5, 0.5],  # 灰色
        [1.0, 0.5, 0.0],  # 橙色
        [0.5, 0.0, 1.0],  # 紫色
        [0.0, 0.5, 0.0],  # 深綠
    ], device=semantic_probs.device)
    
    # 如果類別數超過預定義顏色，生成隨機顏色
    if num_classes > len(color_palette):
        extra_colors = torch.rand((num_classes - len(color_palette), 3), device=semantic_probs.device)
        color_palette = torch.cat([color_palette, extra_colors], dim=0)
    
    # 取前num_classes個顏色
    color_palette = color_palette[:num_classes]
    
    # 計算加權顏色
    colors = torch.matmul(semantic_probs, color_palette)
    
    return colors

def render_semantic_map(viewpoint_camera, pc : GaussianModel, pipe, bg_semantic=None):
    """
    渲染語義地圖
    Args:
        viewpoint_camera: 相機參數
        pc: Gaussian模型
        pipe: 管線參數
        bg_semantic: 背景語義標籤（默認為0）
    Returns:
        semantic_map: (H, W, num_classes) 語義概率圖
    """
    if pc.get_semantic_features is None:
        return None
    
    # 設置背景語義
    if bg_semantic is None:
        bg_semantic = torch.zeros(pc.num_semantic_classes, device="cuda")
        bg_semantic[0] = 1.0  # 假設第一個類別為背景
    
    # 使用語義特徵作為"顏色"進行渲染
    semantic_features = pc.get_semantic_features
    
    # 創建語義渲染器（需要修改或擴展原始渲染器）
    # 這裡可能需要對底層CUDA代碼進行修改以支持多通道輸出
    
    # 暫時的實現：逐類別渲染
    semantic_maps = []
    for class_idx in range(pc.num_semantic_classes):
        class_probs = semantic_features[:, class_idx:class_idx+1].repeat(1, 3)  # 轉換為RGB格式
        result = render(viewpoint_camera, pc, pipe, bg_semantic[class_idx].repeat(3), override_color=class_probs)
        semantic_maps.append(result["render"][0:1])  # 只取一個通道
    
    semantic_map = torch.cat(semantic_maps, dim=0)  # (num_classes, H, W)
    return semantic_map.permute(1, 2, 0)  # (H, W, num_classes)