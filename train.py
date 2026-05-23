import os
import torch
from random import randint
from utils.loss_utils import l1_loss, ssim
from gaussian_renderer import render, network_gui
import sys
from scene import Scene, GaussianModel
from utils.general_utils import safe_state, get_expon_lr_func
import uuid
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser, Namespace
from arguments import ModelParams, PipelineParams, OptimizationParams

try:
    from scipy.spatial import cKDTree
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

from quality_assessment import (
    GaussianQualityNet,
    extract_gaussian_features,
    compute_quality_supervision_signals,
    get_quality_loss
)


class QualityGuidedModerateCleaner:
    
    def __init__(self):
        self.removal_history = []
        
    def clean_artifacts(self, gaussians, quality_net, iteration, max_remove_ratio=0.02):

        with torch.no_grad():
            xyz = gaussians.get_xyz
            scales = gaussians.get_scaling
            opacities = gaussians.get_opacity.squeeze()
            N = xyz.shape[0]
            
            if N < 100:
                return torch.zeros(N, dtype=torch.bool, device='cuda')
            
            features = extract_gaussian_features(gaussians)
            quality_outputs = quality_net(features)
            quality_scores = quality_outputs['quality'].squeeze()
            
            scale_ratios = scales.max(dim=1)[0] / (scales.min(dim=1)[0] + 1e-8)
            
            severe_needles = scale_ratios > 200
            moderate_needles = (scale_ratios > 100) & (scale_ratios <= 200)
            
            very_low_opacity = opacities < 0.005
            low_opacity = (opacities >= 0.005) & (opacities < 0.02)
            
            max_scales = scales.max(dim=1)[0]
            scale_threshold = torch.quantile(max_scales, 0.95)
            oversized = max_scales > scale_threshold
            
            isolated = torch.zeros(N, dtype=torch.bool, device='cuda')
            if SCIPY_AVAILABLE:
                tree = cKDTree(xyz.cpu().numpy())
                distances, _ = tree.query(xyz.cpu().numpy(), k=min(15, N))
                avg_distances = distances[:, 1:].mean(axis=1)
                avg_distances_torch = torch.from_numpy(avg_distances).float().cuda()
                isolation_threshold = torch.quantile(avg_distances_torch, 0.95)
                isolated = avg_distances_torch > isolation_threshold
            
            quality_median = quality_scores.median()
            quality_q25 = torch.quantile(quality_scores, 0.25)
            
            very_low_quality = quality_scores < quality_q25  
            low_quality = quality_scores < quality_median * 0.8  

            severe_geometric = (
                severe_needles.int() + 
                very_low_opacity.int() + 
                (isolated & oversized).int()
            )
            type_a = (severe_geometric >= 2) & low_quality

            moderate_geometric = (
                moderate_needles.int() + 
                low_opacity.int() + 
                isolated.int()
            )
            type_b = (moderate_geometric >= 2) & very_low_quality

            quality_bottom5 = quality_scores < torch.quantile(quality_scores, 0.05)
            type_c = (severe_needles | very_low_opacity | (isolated & oversized)) & quality_bottom5

            quality_bottom3 = quality_scores < torch.quantile(quality_scores, 0.03)
            any_geometric_issue = (
                (scale_ratios > 100) | 
                (opacities < 0.02) | 
                isolated
            )
            type_d = quality_bottom3 & any_geometric_issue

            remove_candidates = type_a | type_b | type_c | type_d

            max_remove = int(N * max_remove_ratio)
            
            if remove_candidates.sum() > max_remove:

                removal_score = torch.zeros(N, device='cuda')
                removal_score += (1.0 - quality_scores) * 10.0
                removal_score += scale_ratios / 50.0    
                removal_score[isolated] += 2.0
                removal_score[oversized] += 1.0                 
                removal_score[~remove_candidates] = -1.0
                
                sorted_indices = torch.argsort(removal_score, descending=True)
                remove_mask = torch.zeros(N, dtype=torch.bool, device='cuda')
                remove_mask[sorted_indices[:max_remove]] = True
            else:
                remove_mask = remove_candidates
            
            if remove_mask.sum() > 0:
                num_removed = remove_mask.sum().item()
                
                print(f"\n{'='*70}")
                print(f"[Iteration {iteration}] Quality-Guided Moderate Cleaning")
                print(f"{'='*70}")
                print(f"  Quality statistics:")
                print(f"    Median quality:               {quality_median:.3f}")
                print(f"    Q25 quality:                  {quality_q25:.3f}")
                print(f"    Very low quality (<Q25):      {very_low_quality.sum():8,}")
                print(f"    Low quality (<80% median):    {low_quality.sum():8,}")
                print(f"\n  Geometric detection:")
                print(f"    Severe needles (>200):        {severe_needles.sum():8,}")
                print(f"    Moderate needles (>100):      {moderate_needles.sum():8,}")
                print(f"    Very low opacity (<0.005):    {very_low_opacity.sum():8,}")
                print(f"    Low opacity (<0.02):          {low_opacity.sum():8,}")
                print(f"    Isolated (top 5%):            {isolated.sum():8,}")
                print(f"    Oversized (top 5%):           {oversized.sum():8,}")
                print(f"\n  Removal breakdown (Geometric + Quality):")
                print(f"    Type A (2+ severe geo + low Q):     {type_a.sum():8,}")
                print(f"    Type B (2+ moderate geo + very low Q): {type_b.sum():8,}")
                print(f"    Type C (1 severe geo + bottom 5% Q): {type_c.sum():8,}")
                print(f"    Type D (bottom 3% Q + any geo):   {type_d.sum():8,}")
                print(f"    Total candidates:             {remove_candidates.sum():8,}")
                print(f"\n  ✂️  ACTUALLY REMOVING:")
                print(f"    ─────────────────────────────────────")
                print(f"    TOTAL:                        {num_removed:6d} / {N:6d} ({num_removed/N*100:.2f}%)")
                print(f"    REMAINING:                    {N-num_removed:6d}")
                print(f"    Avg quality removed:          {quality_scores[remove_mask].mean():.3f}")
                print(f"    Avg quality kept:             {quality_scores[~remove_mask].mean():.3f}")
                print(f"{'='*70}\n")
                
                self.removal_history.append({
                    'iteration': iteration,
                    'num_removed': num_removed,
                    'total': N,
                    'avg_quality_removed': quality_scores[remove_mask].mean().item(),
                    'avg_quality_kept': quality_scores[~remove_mask].mean().item()
                })
                
                return remove_mask
            
            return torch.zeros(N, dtype=torch.bool, device='cuda')


def training(dataset, opt, pipe, testing_iterations, saving_iterations, 
             checkpoint_iterations, checkpoint, debug_from,
             quality_start_iter=15000,
             cleaning_start_iter=18000,
             cleaning_interval=3000):
    
    print("\n" + "="*70)
    print("Quality-Guided Moderate Cleaning")
    print("="*70)
    print(f"Stage 1 (0-{quality_start_iter}): Standard 3DGS")
    print(f"Stage 2 ({quality_start_iter}-{cleaning_start_iter}): Quality Network Training")
    print(f"Stage 3 ({cleaning_start_iter}+): Quality-Guided Moderate Cleaning")
    print(f"  Frequency: every {cleaning_interval} iterations")
    print(f"  Max removal: 2% per iteration")
    print(f"  Strategy: Geometric features + Quality network")
    print("="*70 + "\n")
    
    first_iter = 0
    tb_writer = prepare_output_and_logger(dataset)
    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)
    
    quality_net = GaussianQualityNet(input_dim=16, hidden_dim=64).cuda()
    quality_optimizer = None
    quality_enabled = False
    
    artifact_cleaner = QualityGuidedModerateCleaner()
    
    if checkpoint:
        (model_params, first_iter) = torch.load(checkpoint)
        gaussians.restore(model_params, opt)

    bg_color = [1, 1, 1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, 
                                        opt.depth_l1_weight_final, 
                                        max_steps=opt.iterations)

    viewpoint_stack = scene.getTrainCameras().copy()
    viewpoint_indices = list(range(len(viewpoint_stack)))
    
    ema_loss_for_log = 0.0
    ema_quality_for_log = 0.0

    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress")
    first_iter += 1
    
    for iteration in range(first_iter, opt.iterations + 1):
        if network_gui.conn == None:
            network_gui.try_connect()
        while network_gui.conn != None:
            try:
                net_image_bytes = None
                custom_cam, do_training, pipe.convert_SHs_python, pipe.compute_cov3D_python, keep_alive, scaling_modifer = network_gui.receive()
                if custom_cam != None:
                    net_image = render(custom_cam, gaussians, pipe, background, 
                                     scaling_modifier=scaling_modifer, 
                                     use_trained_exp=dataset.train_test_exp, 
                                     separate_sh=SPARSE_ADAM_AVAILABLE)["render"]
                    net_image_bytes = memoryview((torch.clamp(net_image, min=0, max=1.0) * 255).byte().permute(1, 2, 0).contiguous().cpu().numpy())
                network_gui.send(net_image_bytes, dataset.source_path)
                if do_training and ((iteration < int(opt.iterations)) or not keep_alive):
                    break
            except Exception:
                network_gui.conn = None

        iter_start.record()

        if iteration == quality_start_iter and not quality_enabled:
            print(f"\n{'='*60}")
            print(f"[STAGE 2] Activating Quality Network")
            print(f"Current Gaussians: {gaussians.get_xyz.shape[0]}")
            print(f"{'='*60}\n")
            quality_enabled = True
            quality_optimizer = torch.optim.Adam(quality_net.parameters(), lr=3e-4, weight_decay=1e-4)

        gaussians.update_learning_rate(iteration)

        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        vind = viewpoint_indices.pop(rand_idx)

        if (iteration - 1) == debug_from:
            pipe.debug = True

        bg = torch.rand((3), device="cuda") if opt.random_background else background

        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, 
                          use_trained_exp=dataset.train_test_exp, 
                          separate_sh=SPARSE_ADAM_AVAILABLE)
        image = render_pkg["render"]
        viewspace_point_tensor = render_pkg["viewspace_points"]
        visibility_filter = render_pkg["visibility_filter"]
        radii = render_pkg["radii"]

        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            image *= alpha_mask

        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        ssim_value = ssim(image, gt_image)
        base_loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        Ll1depth = 0.0
        if depth_l1_weight(iteration) > 0 and viewpoint_cam.depth_reliable:
            invDepth = render_pkg["depth"]
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()
            Ll1depth_pure = torch.abs((invDepth - mono_invdepth) * depth_mask).mean()
            Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure
            base_loss += Ll1depth
            Ll1depth = Ll1depth.item()

        quality_metrics = {}
        if quality_enabled:
            loss_dict = get_quality_loss(
                gaussians, quality_net, image, gt_image,
                viewspace_point_tensor, visibility_filter, radii,
                l2_reg_weight=1e-4
            )
            loss = base_loss + 0.0005 * loss_dict["quality_loss"]
            quality_metrics = {
                "quality_mse": loss_dict["quality_mse"].item(),
                "l2_reg": loss_dict["l2_reg"].item(),
                "mean_quality": loss_dict["mean_quality"].item(),
            }
        else:
            loss = base_loss

        loss.backward()
        iter_end.record()

        with torch.no_grad():
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            if quality_enabled and "mean_quality" in quality_metrics:
                ema_quality_for_log = 0.4 * quality_metrics["mean_quality"] + 0.6 * ema_quality_for_log

            if iteration % 10 == 0:
                postfix = {"Loss": f"{ema_loss_for_log:.{5}f}"}
                if quality_enabled:
                    postfix["Q"] = f"{ema_quality_for_log:.{3}f}"
                    postfix["N"] = f"{gaussians.get_xyz.shape[0]}"
                progress_bar.set_postfix(postfix)
                progress_bar.update(10)
            
            if iteration == opt.iterations:
                progress_bar.close()

            # Quality-guided cleaning
            artifact_removed = False
            if (quality_enabled and 
                iteration >= cleaning_start_iter and 
                iteration % cleaning_interval == 0):
                
                prune_mask = artifact_cleaner.clean_artifacts(
                    gaussians, quality_net, iteration, 
                    max_remove_ratio=0.02
                )
                
                if prune_mask.sum() > 0:
                    gaussians.prune_points(prune_mask)
                    artifact_removed = True

            training_report(tb_writer, iteration, Ll1, loss, l1_loss, 
                          iter_start.elapsed_time(iter_end), testing_iterations, 
                          scene, render, (pipe, background, 1., SPARSE_ADAM_AVAILABLE, None, dataset.train_test_exp),
                          dataset.train_test_exp, quality_metrics)

            if iteration in saving_iterations:
                print(f"\n[ITER {iteration}] Saving Gaussians")
                scene.save(iteration)
                if quality_enabled:
                    torch.save(quality_net.state_dict(), 
                             os.path.join(scene.model_path, f"quality_net_{iteration}.pth"))

            # Skip densification if we just removed artifacts
            if artifact_removed:
                if iteration < opt.iterations:
                    gaussians.exposure_optimizer.step()
                    gaussians.exposure_optimizer.zero_grad(set_to_none=True)
                    
                    if use_sparse_adam:
                        visible = radii > 0
                        gaussians.optimizer.step(visible, radii.shape[0])
                        gaussians.optimizer.zero_grad(set_to_none=True)
                    else:
                        gaussians.optimizer.step()
                        gaussians.optimizer.zero_grad(set_to_none=True)
                    
                    if quality_enabled and quality_optimizer is not None:
                        quality_optimizer.step()
                        quality_optimizer.zero_grad(set_to_none=True)
                continue

            if iteration < opt.densify_until_iter:
                gaussians.max_radii2D[visibility_filter] = torch.max(
                    gaussians.max_radii2D[visibility_filter], 
                    radii[visibility_filter]
                )
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, 
                                               scene.cameras_extent, size_threshold, radii)
                
                if iteration % opt.opacity_reset_interval == 0 or (dataset.white_background and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none=True)
                
                if use_sparse_adam:
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none=True)
                else:
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none=True)
                
                if quality_enabled and quality_optimizer is not None:
                    quality_optimizer.step()
                    quality_optimizer.zero_grad(set_to_none=True)

            if iteration in checkpoint_iterations:
                print(f"\n[ITER {iteration}] Saving Checkpoint")
                torch.save((gaussians.capture(), iteration), 
                          scene.model_path + "/chkpnt" + str(iteration) + ".pth")


def prepare_output_and_logger(args):    
    if not args.model_path:
        unique_str = str(uuid.uuid4()) if not os.getenv('OAR_JOB_ID') else os.getenv('OAR_JOB_ID')
        args.model_path = os.path.join("./output/", unique_str[0:10])
    
    print("Output folder: {}".format(args.model_path))
    os.makedirs(args.model_path, exist_ok=True)
    with open(os.path.join(args.model_path, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write(str(Namespace(**vars(args))))

    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(args.model_path)
    return tb_writer


def training_report(tb_writer, iteration, Ll1, loss, l1_loss, elapsed, 
                   testing_iterations, scene, renderFunc, renderArgs, 
                   train_test_exp, quality_metrics=None):
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)
        
        if quality_metrics:
            for key, value in quality_metrics.items():
                tb_writer.add_scalar(f'quality/{key}', value, iteration)

    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        validation_configs = (
            {'name': 'test', 'cameras': scene.getTestCameras()}, 
            {'name': 'train', 'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]}
        )

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    if train_test_exp:
                        image = image[..., image.shape[-1] // 2:]
                        gt_image = gt_image[..., gt_image.shape[-1] // 2:]
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), 
                                           image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), 
                                               gt_image[None], global_step=iteration)
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])          
                print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = ArgumentParser(description="Quality-Guided Moderate Cleaning")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    
    parser.add_argument('--ip', type=str, default="127.0.0.1")
    parser.add_argument('--port', type=int, default=6009)
    parser.add_argument('--debug_from', type=int, default=-1)
    parser.add_argument('--detect_anomaly', action='store_true', default=False)
    parser.add_argument("--test_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[7_000, 30_000])
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument('--disable_viewer', action='store_true', default=False)
    parser.add_argument("--checkpoint_iterations", nargs="+", type=int, default=[])
    parser.add_argument("--start_checkpoint", type=str, default=None)
    
    parser.add_argument("--quality_start", type=int, default=15000)
    parser.add_argument("--cleaning_start", type=int, default=18000)
    parser.add_argument("--cleaning_interval", type=int, default=3000)
    
    args = parser.parse_args(sys.argv[1:])
    args.save_iterations.append(args.iterations)
    
    print("\n" + "="*70)
    print("Quality-Guided Moderate Cleaning")
    print("="*70)
    print(f"Quality start: {args.quality_start}")
    print(f"Cleaning start: {args.cleaning_start}")
    print(f"Cleaning interval: every {args.cleaning_interval} iterations")
    print("="*70 + "\n")

    safe_state(args.quiet)

    if not args.disable_viewer:
        network_gui.init(args.ip, args.port)
    
    torch.autograd.set_detect_anomaly(args.detect_anomaly)
    
    training(
        lp.extract(args), 
        op.extract(args), 
        pp.extract(args), 
        args.test_iterations, 
        args.save_iterations, 
        args.checkpoint_iterations, 
        args.start_checkpoint, 
        args.debug_from,
        args.quality_start,
        args.cleaning_start,
        args.cleaning_interval
    )

    print("\n" + "="*70)
    print("✓ Training Complete!")
    print("="*70)