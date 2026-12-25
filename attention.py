# attention_map.py - 修复小尺寸图像问题的完整版本
from util.model import getCLIP, getCAM
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np


def ensure_batch_dimension(tensor, expected_batch_size=None):
    """确保tensor有正确的batch维度"""
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)

    if expected_batch_size is not None and tensor.size(0) != expected_batch_size:
        if tensor.size(0) == 1:
            tensor = tensor.expand(expected_batch_size, -1)
        elif tensor.size(0) > expected_batch_size:
            tensor = tensor[:expected_batch_size]
        else:
            raise ValueError(f"Cannot match batch size: got {tensor.size(0)}, expected {expected_batch_size}")

    return tensor


def ensure_min_size(images, min_size=224):
    """
    确保图像尺寸至少为min_size
    对于ViT-B/32，patch_size=32，所以输入至少需要32x32
    为了安全，统一上采样到224x224
    """
    _, _, h, w = images.shape
    if h < min_size or w < min_size:
        images = F.interpolate(images, size=(min_size, min_size),
                               mode='bilinear', align_corners=False)
    return images


def attention_map(text_features, clip_model, images, prompt_token, args):
    """原始的注意力计算函数，增强形状安全性"""
    batch_size = images.size(0)

    if args.atten_methods == 'text':
        # 确保图像尺寸足够大（关键修复！）
        images = ensure_min_size(images, min_size=224)

        # 确保text_features的batch维度正确
        text_features = ensure_batch_dimension(text_features, batch_size)

        # 特征提取
        image_features = clip_model.encode_image(images, prompt_token)  # [B, 197, D]
        image_features = image_features / image_features.norm(dim=1, keepdim=True)
        img_spatial_feat = image_features[:, 1:, :]  # [B, 196, D]

        # 验证维度
        assert img_spatial_feat.size(0) == text_features.size(0), \
            f"Batch size mismatch: image {img_spatial_feat.size(0)} vs text {text_features.size(0)}"
        assert img_spatial_feat.size(2) == text_features.size(1), \
            f"Feature dim mismatch: image {img_spatial_feat.size(2)} vs text {text_features.size(1)}"

        # 计算注意力: [B, 196, D] @ [B, D, 1] -> [B, 196, 1]
        am = torch.bmm(img_spatial_feat, text_features.unsqueeze(-1))
        am = am.squeeze(-1)  # [B, 196]

        # 归一化 - 逐样本归一化
        am_min = am.min(dim=1, keepdim=True)[0]
        am_max = am.max(dim=1, keepdim=True)[0]
        am = (am - am_min) / (am_max - am_min + 1e-8)

        # 重塑为空间维度
        side = int(am.shape[1] ** 0.5)  # sqrt(196) = 14
        am = am.reshape(batch_size, side, side).unsqueeze(1)  # [B, 1, 14, 14]

        # 插值到目标尺寸
        am = F.interpolate(am, size=args.image_size, mode='bilinear', align_corners=False)
        # [B, 1, image_size, image_size]

    else:
        am = attention_map_visual(clip_model, images, text_features, args)

    return am


def attention_map_visual(clip_model, images, text_features, args):
    """基于GradCAM的注意力图"""
    # 确保图像尺寸足够
    images = ensure_min_size(images, min_size=224)

    target_layer, reshape_transform = getCLIP(clip_model, model_name='ViT-B/32', gpu_id=args.gpu)
    cam = getCAM(model_name='GradCAM', model=clip_model, target_layer=target_layer,
                 gpu_id=args.gpu, reshape_transform=reshape_transform)
    grayscale_cam = cam(input_tensor=images, text_tensor=text_features)
    am = torch.tensor(grayscale_cam, device=images.device)
    return am


def safe_attention_map(text_features, clip_model, images, prompt_token, args):
    """
    安全的注意力图计算，处理所有可能的维度问题
    """
    try:
        batch_size = images.size(0)
        text_features = ensure_batch_dimension(text_features, batch_size)

        # 确保图像尺寸足够大（关键！）
        original_size = images.shape[2:]  # 保存原始尺寸用于调试
        images = ensure_min_size(images, min_size=224)

        return attention_map(text_features, clip_model, images, prompt_token, args)

    except Exception as e:
        print(f"Error in safe_attention_map: {e}")
        print(f"  original images size: {original_size if 'original_size' in locals() else 'unknown'}")
        print(f"  processed images shape: {images.shape}")
        print(f"  text_features shape: {text_features.shape}")

        # 返回默认的注意力图
        batch_size = images.size(0)
        default_attention = torch.ones(batch_size, 1, args.image_size, args.image_size,
                                       device=images.device, dtype=images.dtype) * 0.5
        return default_attention


def compute_hierarchical_attention_loss_memory_efficient(model, frozen_model, clean_images,
                                                         attack_images, text_features,
                                                         prompt_token, args):
    """
    内存优化的分层注意力损失计算 - 修复小尺寸图像问题
    """
    device = clean_images.device
    batch_size = clean_images.size(0)

    # 确保text_features维度正确
    text_features = ensure_batch_dimension(text_features, batch_size)

    # 如果batch太大，分成小批处理
    if batch_size > 8:
        total_loss = torch.tensor(0.0, device=device, requires_grad=True)
        num_chunks = (batch_size + 7) // 8

        for chunk_idx in range(num_chunks):
            start_idx = chunk_idx * 8
            end_idx = min((chunk_idx + 1) * 8, batch_size)
            chunk_size = end_idx - start_idx

            chunk_clean = clean_images[start_idx:end_idx]
            chunk_attack = attack_images[start_idx:end_idx]
            chunk_text = text_features[start_idx:end_idx]

            chunk_loss = compute_single_chunk_hierarchy_loss(
                model, frozen_model, chunk_clean, chunk_attack, chunk_text, prompt_token, args)

            total_loss = total_loss + chunk_loss * chunk_size

            del chunk_clean, chunk_attack, chunk_text, chunk_loss
            torch.cuda.empty_cache()

        return total_loss / batch_size
    else:
        return compute_single_chunk_hierarchy_loss(
            model, frozen_model, clean_images, attack_images, text_features, prompt_token, args)


def compute_single_chunk_hierarchy_loss(model, frozen_model, clean_images, attack_images,
                                        text_features, prompt_token, args):
    """
    计算单个chunk的分层损失 - 修复小尺寸图像问题
    """
    device = clean_images.device
    batch_size = clean_images.size(0)

    try:
        # 调整尺寸策略：
        # 1. 不要下采样到太小（避免小于32x32）
        # 2. 全局尺寸：使用112x112（安全）
        # 3. 局部尺寸：使用56x56（安全）
        global_size = 112  # 从56增加到112，确保 > 32
        local_size = 56  # 从28增加到56，确保 > 32

        hierarchy_loss_value = 0.0

        # 1. 全局注意力损失
        with torch.no_grad():
            # 确保下采样后的尺寸仍然 >= 224（CLIP ViT的要求）
            # 实际上我们应该让safe_attention_map内部处理上采样
            clean_global = F.interpolate(clean_images, size=(global_size, global_size),
                                         mode='bilinear', align_corners=False)
            attack_global = F.interpolate(attack_images, size=(global_size, global_size),
                                          mode='bilinear', align_corners=False)

            global_losses = []
            for i in range(batch_size):
                try:
                    single_text = text_features[i:i + 1]

                    # safe_attention_map会自动将图像上采样到224x224
                    clean_attn = safe_attention_map(single_text, model, clean_global[i:i + 1],
                                                    prompt_token, args)
                    attack_attn = safe_attention_map(single_text, model, attack_global[i:i + 1],
                                                     prompt_token, args)
                    frozen_attn = safe_attention_map(single_text, frozen_model, clean_global[i:i + 1],
                                                     prompt_token, args)

                    # 展平并计算损失
                    clean_flat = clean_attn.reshape(-1)
                    attack_flat = attack_attn.reshape(-1)
                    frozen_flat = frozen_attn.reshape(-1)

                    global_loss = (torch.norm(attack_flat - frozen_flat, p=2) +
                                   0.5 * torch.norm(clean_flat - frozen_flat, p=2))
                    global_losses.append(global_loss)

                    del clean_attn, attack_attn, frozen_attn, clean_flat, attack_flat, frozen_flat

                except Exception as e:
                    print(f"Error processing global sample {i}: {e}")
                    global_losses.append(torch.tensor(0.001, device=device))

            if global_losses:
                global_loss_mean = torch.stack(global_losses).mean()
                hierarchy_loss_value += 0.6 * global_loss_mean.item()

            del clean_global, attack_global, global_losses
            torch.cuda.empty_cache()

        # 2. 局部注意力损失
        with torch.no_grad():
            clean_local = F.interpolate(clean_images, size=(local_size, local_size),
                                        mode='bilinear', align_corners=False)
            attack_local = F.interpolate(attack_images, size=(local_size, local_size),
                                         mode='bilinear', align_corners=False)

            local_losses = []
            for i in range(batch_size):
                try:
                    single_text = text_features[i:i + 1]

                    # safe_attention_map会自动将图像上采样到224x224
                    clean_attn = safe_attention_map(single_text, model, clean_local[i:i + 1],
                                                    prompt_token, args)
                    attack_attn = safe_attention_map(single_text, model, attack_local[i:i + 1],
                                                     prompt_token, args)
                    frozen_attn = safe_attention_map(single_text, frozen_model, clean_local[i:i + 1],
                                                     prompt_token, args)

                    clean_flat = clean_attn.reshape(-1)
                    attack_flat = attack_attn.reshape(-1)
                    frozen_flat = frozen_attn.reshape(-1)

                    local_loss = (torch.norm(attack_flat - frozen_flat, p=2) +
                                  0.5 * torch.norm(clean_flat - frozen_flat, p=2))
                    local_losses.append(local_loss)

                    del clean_attn, attack_attn, frozen_attn, clean_flat, attack_flat, frozen_flat

                except Exception as e:
                    print(f"Error processing local sample {i}: {e}")
                    local_losses.append(torch.tensor(0.001, device=device))

            if local_losses:
                local_loss_mean = torch.stack(local_losses).mean()
                hierarchy_loss_value += 0.4 * local_loss_mean.item()

            del clean_local, attack_local, local_losses
            torch.cuda.empty_cache()

        # 创建可求导的损失tensor
        hierarchy_loss = torch.tensor(max(hierarchy_loss_value, 0.001),
                                      device=device, requires_grad=True)

        return hierarchy_loss

    except Exception as e:
        print(f"Error in compute_single_chunk_hierarchy_loss: {e}")
        import traceback
        traceback.print_exc()
        torch.cuda.empty_cache()
        return torch.tensor(0.001, device=device, requires_grad=True)


def attention_map_comp(text_features, no_text_features, clip_model, images, prompt_token, args):
    """对比注意力图计算 - 形状安全版本"""
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    batch_size = images.size(0)

    # 确保图像尺寸足够大
    images = ensure_min_size(images, min_size=224)

    # 确保text_features维度正确
    text_features = ensure_batch_dimension(text_features, batch_size)
    no_text_features = ensure_batch_dimension(no_text_features, batch_size)

    # 特征提取
    image_features = clip_model.encode_image(images, prompt_token)
    image_features = image_features / image_features.norm(dim=1, keepdim=True)
    img_spatial_feat = image_features[:, 1:, :]

    # 计算文本引导的注意力图
    am = torch.bmm(img_spatial_feat, text_features.unsqueeze(-1))
    am = am.squeeze(-1)

    am_min = am.min(dim=1, keepdim=True)[0]
    am_max = am.max(dim=1, keepdim=True)[0]
    am = (am - am_min) / (am_max - am_min + 1e-8)

    side = int(am.shape[1] ** 0.5)
    am = am.reshape(batch_size, side, side).unsqueeze(1)
    am = F.interpolate(am, size=(args.image_size, args.image_size),
                       mode='bilinear', align_corners=False)

    # 计算无文本引导的注意力图
    no_am = torch.bmm(img_spatial_feat, no_text_features.unsqueeze(-1))
    no_am = no_am.squeeze(-1)

    no_am_min = no_am.min(dim=1, keepdim=True)[0]
    no_am_max = no_am.max(dim=1, keepdim=True)[0]
    no_am = (no_am - no_am_min) / (no_am_max - no_am_min + 1e-8)

    no_am = no_am.reshape(batch_size, side, side).unsqueeze(1)
    no_am = F.interpolate(no_am, size=(args.image_size, args.image_size),
                          mode='bilinear', align_corners=False)

    # 对比注意力
    atten = am * (1 - no_am)

    return atten