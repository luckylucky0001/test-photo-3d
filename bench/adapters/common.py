"""Convert (camera-to-world pose, intrinsics, z-depth) predictions into the per-view dict format the
MapAnything benchmark expects (same conversion the map-anything VGGT wrapper does)."""

import torch

from mapanything.models.external.vggt.utils.rotation import mat_to_quat
from mapanything.utils.geometry import (
    convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap,
    convert_z_depth_to_depth_along_ray,
    depthmap_to_camera_frame,
    get_rays_in_camera_frame,
)


def to_mapanything_views(c2w, intrinsics, depth_z, conf, height, width):
    """c2w: (B,V,4,4) OpenCV cam->world; intrinsics: (B,V,3,3); depth_z: (B,V,H,W); conf: (B,V,H,W)."""
    res = []
    for v in range(c2w.shape[1]):
        K = intrinsics[:, v].float()
        dz = depth_z[:, v].float()
        pose = c2w[:, v].float()
        pts3d_cam, _ = depthmap_to_camera_frame(dz, K)
        trans = pose[..., :3, 3]
        quats = mat_to_quat(pose[..., :3, :3])
        d_ray = convert_z_depth_to_depth_along_ray(dz, K).unsqueeze(-1)
        _, ray_dirs = get_rays_in_camera_frame(K, height, width, normalize_to_unit_sphere=True)
        pts3d = convert_ray_dirs_depth_along_ray_pose_trans_quats_to_pointmap(ray_dirs, d_ray, trans, quats)
        res.append(
            {
                "pts3d": pts3d,
                "pts3d_cam": pts3d_cam,
                "ray_directions": ray_dirs,
                "depth_along_ray": d_ray,
                "cam_trans": trans,
                "cam_quats": quats,
                "conf": conf[:, v].float() if conf is not None else torch.ones_like(dz),
            }
        )
    return res


def stack_images(views):
    """List of benchmark views -> (B,V,3,H,W) tensor (images already in [0,1] for 'identity' norm)."""
    assert views[0]["data_norm_type"][0] == "identity", views[0]["data_norm_type"]
    return torch.stack([v["img"] for v in views], dim=1)
