import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict

try:
    from scipy.spatial import cKDTree
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False


class GaussianQualityNet(nn.Module):
    
    def __init__(self, input_dim: int = 16, hidden_dim: int = 64):
        super().__init__()

        self.feature_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3), 
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.2)
        )

        self.quality_head = nn.Linear(hidden_dim // 2, 1)
        
    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        x = self.feature_encoder(features)
        quality = torch.sigmoid(self.quality_head(x))
        
        return {'quality': quality}


def extract_gaussian_features(gaussians) -> torch.Tensor:
    with torch.no_grad():
        xyz = gaussians.get_xyz
        scales = gaussians.get_scaling
        opacities = gaussians.get_opacity
        features_dc = gaussians.get_features_dc
        
        N = xyz.shape[0]
        
        pos_x, pos_y, pos_z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        scale_x, scale_y, scale_z = scales[:, 0], scales[:, 1], scales[:, 2]
        scale_ratios = scales.max(dim=1)[0] / (scales.min(dim=1)[0] + 1e-8)
        volumes = scales[:, 0] * scales[:, 1] * scales[:, 2]
        opacity_value = opacities.squeeze()

        C0 = 0.28209479177387814
        approx_rgb = features_dc.squeeze(1) * C0 + 0.5
        approx_rgb = torch.clamp(approx_rgb, 0, 1)
        luminance = 0.299 * approx_rgb[:, 0] + 0.587 * approx_rgb[:, 1] + 0.114 * approx_rgb[:, 2]
        color_variance = torch.var(approx_rgb, dim=1)
        color_norm = torch.norm(approx_rgb, dim=1)

        center_of_mass = xyz.mean(dim=0)
        distances_to_center = torch.norm(xyz - center_of_mass, dim=1)
        local_density = 1.0 / (distances_to_center + 1e-3)
        anisotropy = scale_ratios
        avg_volume = volumes.mean()
        relative_volume = volumes / (avg_volume + 1e-6)
        
        all_features = [
            pos_x, pos_y, pos_z,
            scale_x, scale_y, scale_z,
            scale_ratios, volumes,
            opacity_value,
            luminance, color_variance, color_norm,
            distances_to_center, local_density,
            anisotropy, relative_volume
        ]
        
        features = torch.stack(all_features, dim=1)
        features = torch.nan_to_num(features, nan=0.0, posinf=10.0, neginf=-10.0)
        features = (features - features.mean(dim=0, keepdim=True)) / (features.std(dim=0, keepdim=True) + 1e-6)
        
        return features


def compute_quality_supervision_signals(
    gaussians,
    image: torch.Tensor,
    gt_image: torch.Tensor,
    viewspace_point_tensor: torch.Tensor,
    visibility_filter: torch.Tensor,
    radii: torch.Tensor
) -> torch.Tensor:
    with torch.no_grad():
        N = gaussians.get_xyz.shape[0]
        device = gaussians.get_xyz.device
        quality_scores = torch.ones(N, device=device)
        
        visibility_filter = visibility_filter.squeeze()
        rgb_error = torch.abs(image - gt_image).mean(dim=0)
        visible_gaussians = torch.where(visibility_filter)[0]

        if len(visible_gaussians) > 0:
            vsp_shape = viewspace_point_tensor.shape
            if len(vsp_shape) >= 2 and vsp_shape[1] >= 2:
                try:
                    screen_coords = viewspace_point_tensor[visible_gaussians, :2]
                    if screen_coords.dim() == 2 and screen_coords.shape[1] == 2:
                        H, W = rgb_error.shape
                        pixel_coords = ((screen_coords + 1.0) * 0.5 * torch.tensor([W-1, H-1], device=device)).long()
                        valid_mask = (
                            (pixel_coords[:, 0] >= 0) & (pixel_coords[:, 0] < W) &
                            (pixel_coords[:, 1] >= 0) & (pixel_coords[:, 1] < H)
                        )
                        if valid_mask.sum() > 0:
                            valid_coords = pixel_coords[valid_mask]
                            valid_indices = visible_gaussians[valid_mask]
                            gaussian_errors = rgb_error[valid_coords[:, 1], valid_coords[:, 0]]
                            rgb_quality = torch.ones(N, device=device)
                            rgb_quality[valid_indices] = 1.0 - torch.clamp(gaussian_errors, 0, 1)
                            quality_scores *= rgb_quality
                except Exception:
                    pass

        scales = gaussians.get_scaling
        opacities = gaussians.get_opacity
        opacity_quality = torch.clamp(opacities.squeeze() * 1.5, 0, 1)
        scale_volumes = scales[:, 0] * scales[:, 1] * scales[:, 2]
        median_volume = scale_volumes.median()
        volume_quality = torch.exp(-torch.abs(torch.log(scale_volumes / (median_volume + 1e-6) + 1e-6)))
        
        quality_scores *= (opacity_quality ** 0.5 * volume_quality ** 0.5)
        
        return torch.clamp(quality_scores, 0.1, 1.0) 


def get_quality_loss(
    gaussians,
    quality_net: GaussianQualityNet,
    image: torch.Tensor,
    gt_image: torch.Tensor,
    viewspace_point_tensor: torch.Tensor,
    visibility_filter: torch.Tensor,
    radii: torch.Tensor,
    l2_reg_weight: float = 1e-4
) -> Dict[str, torch.Tensor]:

    gaussian_features = extract_gaussian_features(gaussians)
    quality_outputs = quality_net(gaussian_features)
    quality_pred = quality_outputs['quality'].squeeze()

    gt_quality = compute_quality_supervision_signals(
        gaussians, image, gt_image,
        viewspace_point_tensor, visibility_filter, radii
    )

    quality_loss = F.mse_loss(quality_pred, gt_quality)

    l2_reg = torch.tensor(0., device='cuda')
    for param in quality_net.parameters():
        l2_reg += torch.norm(param, 2)
    
    total_loss = quality_loss + l2_reg_weight * l2_reg
    
    return {
        "quality_loss": total_loss,
        "quality_mse": quality_loss,
        "l2_reg": l2_reg,
        "mean_quality": quality_pred.mean(),
    }


if __name__ == "__main__":
    net = GaussianQualityNet()
    print(f"Network parameters: {sum(p.numel() for p in net.parameters())}")

    class OldNet(nn.Module):
        def __init__(self, input_dim=16, hidden_dim=128):
            super().__init__()
            self.feature_encoder = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.ReLU()
            )
            self.quality_mean_head = nn.Linear(hidden_dim // 2, 1)
            self.quality_logvar_head = nn.Linear(hidden_dim // 2, 1)
            self.uncertainty_head = nn.Linear(hidden_dim // 2, 1)
    
    old_net = OldNet()
    print(f"Old network parameters: {sum(p.numel() for p in old_net.parameters())}")
    print(f"Reduction: {(1 - sum(p.numel() for p in net.parameters()) / sum(p.numel() for p in old_net.parameters())) * 100:.1f}%")