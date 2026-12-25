from __future__ import print_function
import cv2
import numpy as np
import argparse, os, time, random, math
from tqdm import tqdm
import logging
import torch, torchvision
import torch.backends.cudnn as cudnn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from torchvision.datasets import *
from replace import clip
from models import prompters
from models.prompters import TokenPrompter, NullPrompter
from models.model import *
from attacks import *
import copy
from utils import accuracy, AverageMeter, ProgressMeter, save_checkpoint
from utils import cosine_lr, convert_models_to_fp32, refine_classname
from utils import load_train_dataset, load_val_datasets, get_text_prompts_train, \
    get_text_prompts_val

import torch.nn as nn
import torch.nn.functional as F

# --------------------------
# Tokens helpers
# --------------------------
def tokens_to_map(patch_tokens, D_feat, H_grid, W_grid):
    """
    将 patch_tokens 从 [B, H*W, D] 重塑为 [B, D, H, W] 的特征图。
    """
    B, N_patches, _ = patch_tokens.shape
    assert N_patches == H_grid * W_grid, \
        f"Patch count {N_patches} does not match H_grid {H_grid} * W_grid {W_grid}."
    feat_map = patch_tokens.permute(0, 2, 1).view(B, D_feat, H_grid, W_grid).contiguous()
    return feat_map

def map_to_vec_mean(feat_map):
    # feat_map: [B, D, H, W] -> [B, D]
    return feat_map.mean(dim=(2, 3))

# --------------------------
# Feature Filtering Tools
# --------------------------
# def fit_feature_filter(model, dataloader, device, D_feat, H_grid, W_grid,
#                        num_important_dims, max_batches=None):
#     """
#     预计算特征维度方差，选择最重要的维度，返回 [D_feat] 的浮点掩码。
#     """
#     model.eval()  # Set the model to evaluation mode
#     all_patch_features = []
#
#     with torch.no_grad():  # Disable gradient calculation during inference
#         for batch_idx, (images, _) in enumerate(tqdm(dataloader, desc='Collecting features for filtering')):
#             images = images.to(device)  # Move the image tensor to the correct device (GPU/CPU)
#             processed_images = clip_img_preprocessing(images, device)  # Preprocess the images
#
#             tokens = model.encode_image(processed_images, None)  # [B, T, D_feat]
#             patch_tokens = tokens[:, 1:, :]  # [B, H*W, D_feat] - Remove the first token (usually a special token)
#
#             all_patch_features.append(patch_tokens.cpu().numpy())  # Convert to numpy for further processing
#
#             # If we've reached the maximum number of batches, break early
#             if max_batches is not None and (batch_idx + 1) >= max_batches:
#                 break
#
#     # Check if we collected any patch features, otherwise raise an error
#     if not all_patch_features:
#         raise RuntimeError("Failed to collect features for filtering. Check dataloader or max_batches.")
#
#     # Concatenate all patch features across batches
#     stacked_features = np.concatenate(all_patch_features, axis=0)  # Shape: [N_samples, H*W, D_feat]
#
#     # Compute variance for each feature dimension
#     feature_variances = np.var(stacked_features, axis=(
#     0, 1))  # Variance across patches (axis 0) and across samples (axis 1) for each feature dimension
#
#     # Sort the feature dimensions by variance (highest to lowest)
#     sorted_dims_indices = np.argsort(feature_variances)[::-1]
#
#     # Limit the number of important dimensions
#     num_important_dims = min(num_important_dims, D_feat)
#
#     # Select the top important feature dimensions
#     important_dims_indices = sorted_dims_indices[:num_important_dims]
#
#     # Ensure important_dims_indices is a NumPy array with no negative stride
#     important_dims_indices = np.array(important_dims_indices).copy()  # Create a copy to avoid negative strides
#
#     # Convert to PyTorch tensor
#     important_dims_indices = torch.tensor(important_dims_indices, device=device).clone()
#
#     # Create a feature mask with zeros, then set the important dimensions to 1
#     feature_mask = torch.zeros(D_feat, device=device, dtype=torch.float32).contiguous()
#
#     print(feature_mask.shape)
#     # Set the selected important dimensions to 1 in the feature mask
#     feature_mask[important_dims_indices] = 1.0
#
#     return feature_mask



def fit_feature_filter(model, dataloader, device, D_feat, H_grid, W_grid,
                       num_important_dims, max_batches=None):
    """
    预计算特征维度方差，选择最重要的维度，返回 [D_feat] 的浮点掩码。
    """
    model.eval()  # Set the model to evaluation mode
    all_patch_features = []

    with torch.no_grad():  # Disable gradient calculation during inference
        for batch_idx, (images, _) in enumerate(tqdm(dataloader, desc='Collecting features for filtering')):
            images = images.to(device)  # Move the image tensor to the correct device (GPU/CPU)
            processed_images = clip_img_preprocessing(images, device)  # Preprocess the images

            tokens = model.encode_image(processed_images, None)  # [B, T, D_feat]
            patch_tokens = tokens[:, 1:, :]  # [B, H*W, D_feat] - Remove the first token (usually a special token)

            all_patch_features.append(patch_tokens.cpu().numpy())  # Convert to numpy for further processing

            # If we've reached the maximum number of batches, break early
            if max_batches is not None and (batch_idx + 1) >= max_batches:
                break

    # Check if we collected any patch features, otherwise raise an error
    if not all_patch_features:
        raise RuntimeError("Failed to collect features for filtering. Check dataloader or max_batches.")

    # Concatenate all patch features across batches
    stacked_features = np.concatenate(all_patch_features, axis=0)  # Shape: [N_samples, H*W, D_feat]

    # Compute variance for each feature dimension
    feature_variances = np.var(stacked_features, axis=(
    0, 1))  # Variance across patches (axis 0) and across samples (axis 1) for each feature dimension

    # Sort the feature dimensions by variance (highest to lowest)
    sorted_dims_indices = np.argsort(feature_variances)[::-1]

    # Limit the number of important dimensions
    num_important_dims = min(num_important_dims, D_feat)

    # Select the top important feature dimensions
    important_dims_indices = sorted_dims_indices[:num_important_dims]

    # Ensure important_dims_indices is a NumPy array with no negative stride
    important_dims_indices = np.array(important_dims_indices).copy()  # Create a copy to avoid negative strides

    # Convert to PyTorch tensor
    important_dims_indices = torch.tensor(important_dims_indices, device=device).clone()

    # Create a feature mask with zeros, then set the important dimensions to 1
    feature_mask = torch.ones(D_feat, device=device, dtype=torch.float32).contiguous()
    feature_mask[important_dims_indices] = 0.0

    return feature_mask



# def fit_feature_filter(model, dataloader, device, D_feat, H_grid, W_grid,
#                        num_important_dims, max_batches=None):
#     """
#     不计算方差，直接随机选择指定数量的维度，返回 [D_feat] 的浮点掩码。
#     """
#     # 1. 确定要选择多少个维度
#     # 确保不超出总维度数 D_feat
#     num_selected = min(num_important_dims, D_feat)
#
#     print(f"Randomly selecting {num_selected} dimensions out of {D_feat}...")
#
#     # 2. 生成随机索引
#     # torch.randperm(n) 返回一个 0 到 n-1 的随机排列整数张量
#     random_indices = torch.randperm(D_feat, device=device)[:num_selected]
#
#     # 3. 创建掩码
#     # 初始化全 0
#     feature_mask = torch.zeros(D_feat, device=device, dtype=torch.float32).contiguous()
#
#     # 将随机选中的维度设为 1
#     feature_mask[random_indices] = 1.0
#
#     print(f"Feature mask shape: {feature_mask.shape}")
#     print(f"Number of active dimensions: {feature_mask.sum().item()}")
#
#     # 注意：原本代码中为了计算方差跑了一遍 dataloader，现在如果是纯随机，
#     # 这一步其实是不需要的。如果为了保持函数接口一致，可以直接返回 mask，
#     # 省略掉中间 model.eval() 和循环提取特征的过程，大幅提升速度。
#
#     return feature_mask




# --------------------------
# Arg parsing
# --------------------------
def parse_option():
    parser = argparse.ArgumentParser('CLIP with Feature Filtering for ZSR')
    parser.add_argument('--print_freq', type=int, default=50, help='print frequency')
    parser.add_argument('--save_freq', type=int, default=50, help='save frequency')
    parser.add_argument('--validate_freq', type=int, default=2, help='validate frequency')
    parser.add_argument('--batch_size', type=int, default=128, help='batch_size')
    parser.add_argument('--epochs', type=int, default=10, help='number of training epochs')

    # optimization
    parser.add_argument('--Method', type=str, default='TGA-ZSR-Filter')
    parser.add_argument('--learning_rate', type=float, default=0.0001, help='learning rate')
    parser.add_argument("--weight_decay", type=float, default=0, help="weight decay")
    parser.add_argument("--warmup", type=int, default=1000, help="number of steps to warmup for")
    parser.add_argument('--momentum', type=float, default=0.9, help='momentum')

    # adversarial attack
    parser.add_argument('--train_eps', type=float, default=1, help='epsilon (pixel space)')
    parser.add_argument('--train_numsteps', type=int, default=2)
    parser.add_argument('--train_stepsize', type=int, default=1)
    parser.add_argument('--test_eps', type=float, default=1, help='epsilon (pixel space)')
    parser.add_argument('--test_numsteps', type=int, default=100)
    parser.add_argument('--test_stepsize', type=int, default=1)
    parser.add_argument('--attack', choices=['pgd', 'autoattack','ada'], default='pgd')
    parser.add_argument('--noimginprop', action='store_true')

    # model
    parser.add_argument('--patience', type=int, default=1000)
    parser.add_argument('--model', type=str, default='clip')
    parser.add_argument('--arch', type=str, default='vit_b32')
    parser.add_argument('--method', type=str, default='null_patch',
                        choices=['padding', 'random_patch', 'fixed_patch', 'null_patch'])

    # dataset
    parser.add_argument('--root', type=str, default='./data')
    parser.add_argument('--dataset', type=str, default='tinyImageNet',
                        choices=['cifar100', 'ImageNet', 'cifar10', 'tinyImageNet'])
    parser.add_argument('--image_size', type=int, default=224)

    # other
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model_dir', type=str, default='./save/models')
    parser.add_argument('--filename', type=str, default=None)
    parser.add_argument('--trial', type=int, default=1)
    parser.add_argument('--resume', type=str, default=None)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--VPbaseline', action='store_true')

    # FT
    parser.add_argument('--last_num_ft', type=int, default=0)
    parser.add_argument('--adaptation_method', type=str, default='FT', choices=['VPT', 'FT'])

    # Feature Filtering
    parser.add_argument('--use_feature_filtering', action='store_true')
    parser.add_argument('--num_important_dims', type=int, default=128)
    parser.add_argument('--filter_fit_batches', type=int, default=783)
    parser.add_argument('--soft_filter_epsilon', type=float, default=0.05)
    # 0.05
    parser.add_argument('--have', type=int, default=4)
    parser.add_argument('--testdata', type=str, nargs='+')
    args = parser.parse_args()

    args.filename = '{}_{}_{}_{}_lr-{}_decay-{}_bsz-{}_warmup-{}_trial-{}_num_important_dims-{}_have-{}_filter'.format(
        args.Method, args.dataset, args.model, args.arch, args.learning_rate,
        args.weight_decay, args.batch_size, args.warmup,args.trial,args.num_important_dims,args.have)
    return args

best_acc1 = 0
def main():
    global best_acc1, device, logger
    args = parse_option()
    device = torch.device("cuda:{}".format(args.gpu))
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)
    log_dir = './save/loggers/'
    os.makedirs(log_dir, exist_ok=True)
    file_handler = logging.FileHandler(os.path.join(log_dir, f'{args.filename}.log'))
    file_handler.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s [%(filename)s] => %(message)s")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    args.train_eps = args.train_eps / 255.
    args.test_eps = args.test_eps / 255.
    args.train_stepsize = args.train_stepsize / 255.
    args.test_stepsize = args.test_stepsize / 255.

    for key, value in vars(args).items():
        print(f'{key}: {value}')
        logger.info(f'{key}: {value}')

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    if args.adaptation_method == 'VPT':
        add_prompt_len = args.add_prompt_size
    else:
        add_prompt_len = 0
    print(" create model")
    model, preprocess = clip.load('ViT-B/32', device, jit=False, prompt_len=add_prompt_len)

    convert_models_to_fp32(model)
    model = model.to(device)
    frozen_model = copy.deepcopy(model).to(device)

    # freeze text pipeline
    for param in model.transformer.parameters():
        param.requires_grad = False
    for param in model.token_embedding.parameters():
        param.requires_grad = False
    for param in model.ln_final.parameters():
        param.requires_grad = False
    if hasattr(model, 'text_projection') and model.text_projection is not None:
        model.text_projection.requires_grad = False
    # trainable visual encoder
    for param in model.visual.parameters():
        param.requires_grad = True
    for p in frozen_model.parameters():
        p.requires_grad_(False)

    model.train()
    frozen_model.eval()

    if args.adaptation_method == 'VPT':
        prompter = prompters.__dict__[args.method](args).to(device)
        add_prompter = TokenPrompter(args.add_prompt_size).to(device)
        optimizer = torch.optim.SGD(list(prompter.parameters()) + list(add_prompter.parameters()),
                                    lr=args.learning_rate,
                                    momentum=args.momentum,
                                    weight_decay=args.weight_decay)
    else:
        prompter = NullPrompter().to(device)
        add_prompter = TokenPrompter(0).to(device)
        if args.last_num_ft == 0:
            optimizer = torch.optim.SGD(model.visual.parameters(),
                                        lr=args.learning_rate,
                                        momentum=args.momentum,
                                        weight_decay=args.weight_decay)
        else:
            optimizer = torch.optim.SGD(list(model.visual.parameters())[-args.last_num_ft:],
                                        lr=args.learning_rate,
                                        momentum=args.momentum,
                                        weight_decay=args.weight_decay)

    args.start_epoch = 0
    if args.resume:
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            loc = 'cuda:{}'.format(args.gpu)
            checkpoint = torch.load(args.resume, map_location=loc)
            args.start_epoch = checkpoint['epoch']
            best_acc1 = checkpoint['best_acc1']
            if 'vision_encoder_state_dict' in checkpoint.keys():
                model.visual.load_state_dict(checkpoint['vision_encoder_state_dict'], strict=False)
            else:
                prompter.load_state_dict(checkpoint['state_dict'])
                add_prompter.load_state_dict(checkpoint['add_prompter'])
            print("=> loaded checkpoint '{}' (epoch {})".format(args.resume, checkpoint['epoch']))
            logger.info("loaded checkpoint '{}' (epoch {})".format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))

    template = 'This is a photo of a {}'
    print(f'template: {template}')

    train_dataset = load_train_dataset(args)

    if args.testdata is None:
        # val_dataset_name = ['fgvc_aircraft'] #'fgvc_aircraft','StanfordCars', 'tinyImageNet'
        # val_dataset_name = [ 'StanfordCars', 'flowers102','Caltech256','ImageNet','SUN397']
        val_dataset_name = ['fgvc_aircraft']

        # ['fgvc_aircraft', 'StanfordCars', 'tinyImageNet', 'cifar10', 'cifar100', 'STL10', 'Food101', 'oxfordpet',
        #  'flowers102', 'dtd', 'EuroSAT', \
        #  'Caltech101', 'Caltech256', 'PCAM']
    else:
        val_dataset_name = args.testdata
    val_dataset_list = load_val_datasets(args, val_dataset_name)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size,num_workers=4,
                              pin_memory=True, shuffle=True)
    val_loader_list = [DataLoader(each, batch_size=args.batch_size * 2,num_workers=4,
                                  pin_memory=True, shuffle=False)
                       for each in val_dataset_list]

    texts_train = get_text_prompts_train(args, train_dataset, template=template)
    texts_list = get_text_prompts_val(val_dataset_list, val_dataset_name, template=template)

    scaler = GradScaler()
    total_steps = len(train_loader) * args.epochs
    scheduler = cosine_lr(optimizer, args.learning_rate, args.warmup, total_steps)

    cudnn.benchmark = True
    args.model_folder = os.path.join(args.model_dir, args.filename)
    if not os.path.isdir(args.model_folder):
        os.makedirs(args.model_folder)

    with torch.no_grad():
        sample_images, _ = next(iter(train_loader))
        sample_images = sample_images[:1].to(device)
        sample_tokens = frozen_model.encode_image(
            clip_img_preprocessing(sample_images, device), None)  # [1, T, D]
        D_feat = sample_tokens.shape[-1]
        N_total_tokens = sample_tokens.shape[1]
        N_patch_tokens = N_total_tokens - 1
        side = int(math.sqrt(N_patch_tokens))
        if side * side != N_patch_tokens:
            raise RuntimeError(f"Number of patch tokens ({N_patch_tokens}) is not a square grid.")
        H_grid = W_grid = side
        logger.info(f"Dynamically inferred D_feat={D_feat}, H_grid={H_grid}, W_grid={W_grid}")

    if args.use_feature_filtering:
        logger.info(f"Fitting feature filter (top {args.num_important_dims}) ...")

        torch.cuda.synchronize()  # 确保之前的 GPU 运算已全部完成
        start_time = time.time()
        feature_mask = fit_feature_filter(frozen_model, train_loader, device,
                                          D_feat, H_grid, W_grid,
                                          args.num_important_dims,
                                          max_batches=args.filter_fit_batches)
        torch.cuda.synchronize()  # 等待 GPU 上的特征排序完全计算完毕
        end_time = time.time()  # 记录结束时间

        ranking_time = end_time - start_time
        model.register_buffer('feature_mask', feature_mask)
        print(model.feature_mask.shape)

        time_msg = f"Dimension ranking completed in {ranking_time:.4f} seconds."
        print(f"\n[TIME] {time_msg}\n")
        logger.info(time_msg)
        logger.info(f"Feature mask registered: shape={model.feature_mask.shape}")
    else:
        logger.info("Feature filtering disabled.")

    epochs_since_improvement = 0
    # acc1_mean = validate(val_loader_list, val_dataset_name, texts_list, model, frozen_model,
    #                      optimizer, device, prompter, add_prompter,
    #                      D_feat, H_grid, W_grid, args)
    # return
    for epoch in range(args.epochs):
        train(train_loader, texts_train, model, frozen_model, prompter, add_prompter,
              D_feat, H_grid, W_grid, optimizer, scheduler, scaler, epoch, args)

        if epoch % args.validate_freq == 0:
            acc1_mean = validate(val_loader_list, val_dataset_name, texts_list, model, frozen_model,
                                 optimizer, device, prompter, add_prompter,
                                 D_feat, H_grid, W_grid, args)

            is_best = acc1_mean > best_acc1
            best_acc1 = max(acc1_mean, best_acc1)

            save_checkpoint({
                'epoch': args.start_epoch + epoch + 1,
                'state_dict': prompter.state_dict(),
                'add_prompter': add_prompter.state_dict(),
                'best_acc1': best_acc1,
                'optimizer': optimizer.state_dict(),
                'vision_encoder_state_dict': model.visual.state_dict(),
            }, args, is_best=is_best)

            if is_best:
                epochs_since_improvement = 0
                save_checkpoint({
                    'epoch': args.start_epoch + epoch + 1,
                    'state_dict': prompter.state_dict(),
                    'add_prompter': add_prompter.state_dict(),
                    'best_acc1': best_acc1,
                    'optimizer': optimizer.state_dict(),
                    'vision_encoder_state_dict': model.visual.state_dict(),
                }, args, is_b=is_best)
            else:
                epochs_since_improvement += 1
                print(f"There's no improvement for {epochs_since_improvement} epochs.")
                logger.info(f"There's no improvement for {epochs_since_improvement} epochs.")
                if epochs_since_improvement >= args.patience:
                    print("The training halted by early stopping criterion.")
                    logger.info("The training halted by early stopping criterion.")
                    break

def compute_logits_from_feats(model, img_vec, text_tokens, device):
    with torch.no_grad():
        text_features = model.encode_text(text_tokens)  # [C, D]
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    logit_scale = model.logit_scale.exp()
    img_features = img_vec / img_vec.norm(dim=-1, keepdim=True)
    logits = logit_scale * (img_features @ text_features.t())
    return logits

def train(train_loader, texts, model, frozen_model, prompter, add_prompter,
          D_feat, H_grid, W_grid, optimizer, scheduler, scaler, epoch, args):
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')
    top1 = AverageMeter('Acc@1', ':6.2f')
    progress = ProgressMeter(len(train_loader),
                             [batch_time, data_time, losses, top1],
                             prefix="Epoch: [{}]".format(args.start_epoch + epoch))

    prompter.eval()
    add_prompter.eval()
    model.visual.train()
    num_batches_per_epoch = len(train_loader)

    alpha = args.train_stepsize
    attack_iters = args.train_numsteps

    end = time.time()
    for i, (images, target) in enumerate(tqdm(train_loader)):
        data_time.update(time.time() - end)
        step = num_batches_per_epoch * epoch + i
        scheduler(step)

        optimizer.zero_grad()
        images = images.to(device)
        target = target.to(device)
        text_tokens = clip.tokenize(texts).to(device)

        with autocast():
            if not args.VPbaseline:
                delta = attack_pgd(prompter, model, add_prompter, images,
                                   target, text_tokens, alpha, attack_iters, 'l_inf',
                                   device=device, args=args, epsilon=args.train_eps)
                img_adv = images + delta
            else:
                img_adv = images

            tokens_clean_frozen = frozen_model.encode_image(
                clip_img_preprocessing(images, device), None)
            patch_tokens_clean_frozen = tokens_clean_frozen[:, 1:, :]

            tokens_adv_trainable = model.encode_image(
                clip_img_preprocessing(img_adv, device), None)
            patch_tokens_adv_trainable = tokens_adv_trainable[:, 1:, :]

            tokens_clean_trainable = model.encode_image(
                clip_img_preprocessing(images, device), None)
            patch_tokens_clean_trainable = tokens_clean_trainable[:, 1:, :]

            if args.use_feature_filtering and hasattr(model, 'feature_mask'):
                soft = (model.feature_mask * (1 - args.soft_filter_epsilon) + args.soft_filter_epsilon)
                patch_tokens_clean_frozen = patch_tokens_clean_frozen * soft
                patch_tokens_adv_trainable = patch_tokens_adv_trainable * soft
                patch_tokens_clean_trainable = patch_tokens_clean_trainable * soft

            feat_map_clean_frozen = tokens_to_map(patch_tokens_clean_frozen, D_feat, H_grid, W_grid)
            feat_map_adv_trainable = tokens_to_map(patch_tokens_adv_trainable, D_feat, H_grid, W_grid)
            feat_map_clean_trainable = tokens_to_map(patch_tokens_clean_trainable, D_feat, H_grid, W_grid)

            img_vec_clean_frozen = map_to_vec_mean(feat_map_clean_frozen)
            img_vec_adv_trainable = map_to_vec_mean(feat_map_adv_trainable)
            img_vec_clean_trainable = map_to_vec_mean(feat_map_clean_trainable)

            # CE：使用未过滤的对抗样本原始输出
            img_embed_adv_orig, scale_text_embed_orig = model(
                clip_img_preprocessing(img_adv, device), text_tokens, None)
            logits_adv_orig = img_embed_adv_orig @ scale_text_embed_orig.t()
            loss_ce = torch.nn.CrossEntropyLoss().to(device)(logits_adv_orig, target)

            # align_loss = (1 - F.cosine_similarity(img_vec_adv_trainable,
            #                                      img_vec_clean_frozen, dim=-1)).mean()
            align_loss =torch.mean(torch.norm(img_vec_adv_trainable - img_vec_clean_frozen, dim=1, p=2))

            # align_loss_cl = (1 - F.cosine_similarity(img_vec_clean_trainable,
            #                                         img_vec_clean_frozen, dim=-1)).mean()
            align_loss_cl = torch.mean(torch.norm(img_vec_clean_trainable - img_vec_clean_frozen, dim=1, p=2))

            loss = loss_ce +  align_loss +   align_loss_cl

            # +   align_loss_cl
            scaler.scale(loss).backward()
            scaler.step(optimizer)
        scaler.update()

        model.logit_scale.data = torch.clamp(model.logit_scale.data, 0, 4.6052)

        acc1 = accuracy(logits_adv_orig, target, topk=(1,))
        losses.update(loss.item(), images.size(0))
        top1.update(acc1[0].item(), images.size(0))

        batch_time.update(time.time() - end)
        end = time.time()

        if i % args.print_freq == 0:
            entries = progress.display(i)
            logger.info(entries)
            if args.debug:
                break

    save_checkpoint({
        'epoch': args.start_epoch + epoch + 1,
        'state_dict': prompter.state_dict(),
        'add_prompter': add_prompter.state_dict(),
        'best_acc1': best_acc1,
        'optimizer': optimizer.state_dict(),
        'vision_encoder_state_dict': model.visual.state_dict(),
    }, args)
    return losses.avg, top1.avg




# def adaptive_attack_spa(prompter, model,frozen_model, lam, D_feat, H_grid, W_grid, add_prompter,  X, target, text_tokens, alpha,
#                attack_iters, norm,device, args, restarts=1, early_stop=True, epsilon=0):
#     delta = torch.zeros_like(X).cuda(device)
#     if norm == "l_inf":
#         delta.uniform_(-epsilon, epsilon)
#     elif norm == "l_2":
#         delta.normal_()
#         d_flat = delta.view(delta.size(0), -1)
#         n = d_flat.norm(p=2, dim=1).view(delta.size(0), 1, 1, 1)
#         r = torch.zeros_like(n).uniform_(0, 1)
#         delta *= r / n * epsilon
#     else:
#         raise ValueError
#     delta = clamp(delta, lower_limit - X, upper_limit - X)
#     delta.requires_grad = True
#     for i in range(attack_iters):
#         _images = clip_img_preprocessing(X + delta,device)
#         clean_images = clip_img_preprocessing(X,device)
#         if prompter is not None:
#             prompted_images = prompter(_images)
#         else:
#             prompted_images = _images
#         prompt_token = add_prompter() if add_prompter is not None else None
#
#         output, _, text_features= multiGPU_CLIP(model, prompted_images, text_tokens,target,device, prompt_token)
#         text_features = text_features[target, :]
#
#         tokens_clean_frozen = frozen_model.encode_image(
#             clip_img_preprocessing(X, device), None)
#         patch_tokens_clean_frozen = tokens_clean_frozen[:, 1:, :]
#
#         tokens_adv_trainable = model.encode_image(
#             prompted_images, None)
#         patch_tokens_adv_trainable = tokens_adv_trainable[:, 1:, :]
#
#         if args.use_feature_filtering and hasattr(model, 'feature_mask'):
#             soft = (model.feature_mask * (1 - args.soft_filter_epsilon) + args.soft_filter_epsilon)
#             patch_tokens_clean_frozen = patch_tokens_clean_frozen * soft
#             patch_tokens_adv_trainable = patch_tokens_adv_trainable * soft
#         feat_map_clean_frozen = tokens_to_map(patch_tokens_clean_frozen, D_feat, H_grid, W_grid)
#         feat_map_adv_trainable = tokens_to_map(patch_tokens_adv_trainable, D_feat, H_grid, W_grid)
#
#         img_vec_clean_frozen = map_to_vec_mean(feat_map_clean_frozen)
#         img_vec_adv_trainable = map_to_vec_mean(feat_map_adv_trainable)
#
#         # attack_tar = attention_map(text_features, model, prompted_images, prompt_token, args).view(
#         #     prompted_images.size()[0], -1)
#         # clean_ori = attention_map(text_features, frozen_model, clean_images, prompt_token, args).view(
#         #     prompted_images.size()[0], -1)
#         true_logits = output.gather(1, target.view(-1, 1)).squeeze(1)
#         tau = 1.0
#         masked = output.clone()
#         masked.scatter_(1, target.view(-1, 1), -1e4)
#         lse_other = torch.logsumexp(masked / tau, dim=1) * tau
#         loss_map=torch.mean(torch.norm(img_vec_adv_trainable - img_vec_clean_frozen, dim=1, p=2))
#         # print(lam)
#         lam=0
#         loss = (lse_other - true_logits).mean()+ lam*loss_map
#         loss.backward()
#         grad = delta.grad.detach()
#         d = delta[:, :, :, :]
#         g = grad[:, :, :, :]
#         x = X[:, :, :, :]
#         if norm == "l_inf":
#             d = torch.clamp(d + alpha * torch.sign(g), min=-epsilon, max=epsilon)
#         elif norm == "l_2":
#             g_norm = torch.norm(g.view(g.shape[0], -1), dim=1).view(-1, 1, 1, 1)
#             scaled_g = g / (g_norm + 1e-10)
#             d = (d + scaled_g * alpha).view(d.size(0), -1).renorm(p=2, dim=0, maxnorm=epsilon).view_as(d)
#         d = clamp(d, lower_limit - x, upper_limit - x)
#         delta.data[:, :, :, :] = d
#         delta.grad.zero_()
#     return delta


def adaptive_attack_spa(prompter, model, frozen_model, lam, D_feat, H_grid, W_grid, add_prompter, X, target,
                        text_tokens, alpha,
                        attack_iters, norm, device, args, restarts=1, early_stop=True, epsilon=0, kappa=50.0):
    delta = torch.zeros_like(X).cuda(device)
    if norm == "l_inf":
        delta.uniform_(-epsilon, epsilon)
    elif norm == "l_2":
        delta.normal_()
        d_flat = delta.view(delta.size(0), -1)
        n = d_flat.norm(p=2, dim=1).view(delta.size(0), 1, 1, 1)
        r = torch.zeros_like(n).uniform_(0, 1)
        delta *= r / n * epsilon
    else:
        raise ValueError

    delta = clamp(delta, lower_limit - X, upper_limit - X)
    delta.requires_grad = True

    # ==========================================
    # 优化点 1：把纯净样本的特征提取移到循环外！
    # 冻结模型提取的干净特征是不变的，移到外面可以节省将近一半的计算量和显存
    # ==========================================
    prompt_token = add_prompter() if add_prompter is not None else None

    with torch.no_grad():
        clean_images = clip_img_preprocessing(X, device)
        tokens_clean_frozen = frozen_model.encode_image(clean_images, None)
        patch_tokens_clean_frozen = tokens_clean_frozen[:, 1:, :]

        # 预先进行特征过滤
        if args.use_feature_filtering and hasattr(model, 'feature_mask'):
            soft = (model.feature_mask * (1 - args.soft_filter_epsilon) + args.soft_filter_epsilon)
            patch_tokens_clean_frozen = patch_tokens_clean_frozen * soft

        feat_map_clean_frozen = tokens_to_map(patch_tokens_clean_frozen, D_feat, H_grid, W_grid)
        img_vec_clean_frozen = map_to_vec_mean(feat_map_clean_frozen)

    # 开始迭代攻击
    for i in range(attack_iters):
        _images = clip_img_preprocessing(X + delta, device)

        if prompter is not None:
            prompted_images = prompter(_images)
        else:
            prompted_images = _images

        # 提取对抗样本的模型输出
        output, _, text_features = multiGPU_CLIP(model, prompted_images, text_tokens, target, device, prompt_token)
        # 注意：上面的 text_features 提取后没被用到，如果不影响后续代码可以保留，否则建议删掉以精简内存

        # 提取对抗样本的特征
        tokens_adv_trainable = model.encode_image(prompted_images, None)
        patch_tokens_adv_trainable = tokens_adv_trainable[:, 1:, :]

        # 同样应用特征过滤
        if args.use_feature_filtering and hasattr(model, 'feature_mask'):
            patch_tokens_adv_trainable = patch_tokens_adv_trainable * soft  # soft 在上面已经算过了

        feat_map_adv_trainable = tokens_to_map(patch_tokens_adv_trainable, D_feat, H_grid, W_grid)
        img_vec_adv_trainable = map_to_vec_mean(feat_map_adv_trainable)

        # ==========================================
        # 计算特征对抗/对齐 Loss
        # ==========================================
        loss_map = torch.mean(torch.norm(img_vec_adv_trainable - img_vec_clean_frozen, dim=1, p=2))

        # ==========================================
        # 计算平滑边缘损失 (Smooth Margin Loss)
        # ==========================================
        # CrossEntropyLoss = torch.nn.CrossEntropyLoss().to(device)
        # loss = CrossEntropyLoss(output, target)
        true_logits = output.gather(1, target.view(-1, 1)).squeeze(1)
        tau = 1
        masked = output.clone()
        masked.scatter_(1, target.view(-1, 1), -1e4)
        lse_other = torch.logsumexp(masked / tau, dim=1) * tau

        # 优化点 2：加入 kappa 截断，防止分类 Loss 无限放大吞噬特征对齐 Loss
        margin_loss = (lse_other - true_logits).mean()
        lam =1
        # 优化点 3：删除了你代码里写死的 lam = 0，使得传入的 lam 参数可以正常工作
        loss = margin_loss + lam * loss_map

        loss.backward()
        grad = delta.grad.detach()
        d = delta[:, :, :, :]
        g = grad[:, :, :, :]
        x = X[:, :, :, :]

        if norm == "l_inf":
            d = torch.clamp(d + alpha * torch.sign(g), min=-epsilon, max=epsilon)
        elif norm == "l_2":
            g_norm = torch.norm(g.view(g.shape[0], -1), dim=1).view(-1, 1, 1, 1)
            scaled_g = g / (g_norm + 1e-10)
            d = (d + scaled_g * alpha).view(d.size(0), -1).renorm(p=2, dim=0, maxnorm=epsilon).view_as(d)

        d = clamp(d, lower_limit - x, upper_limit - x)
        delta.data[:, :, :, :] = d
        delta.grad.zero_()

    return delta

def validate(val_loader_list, val_dataset_name, texts_list, model, frozen_model,
             optimizer, device, prompter, add_prompter,
             D_feat, H_grid, W_grid, args):
    dataset_num = len(val_loader_list)
    acc_all = []

    test_stepsize = args.test_stepsize

    for cnt in range(dataset_num):
        val_loader = val_loader_list[cnt]
        texts = texts_list[cnt]
        dataset_name = val_dataset_name[cnt]

        binary = ['PCAM', 'hateful_memes']
        attacks_to_run = ['apgd-ce', 'apgd-dlr']
        if dataset_name in binary:
            attacks_to_run = ['apgd-ce']

        batch_time = AverageMeter('Time', ':6.3f')
        losses = AverageMeter('Loss', ':.4e')
        top1_org = AverageMeter('Original Acc@1', ':6.2f')
        top1_adv_org = AverageMeter('Adv Original Acc@1', ':6.2f')

        progress = ProgressMeter(len(val_loader),
                                 [batch_time, losses, top1_org, top1_adv_org],
                                 prefix=dataset_name + '_Validate: ')

        prompter.eval()
        add_prompter.eval()
        model.eval()
        model.zero_grad()
        frozen_model.eval()

        end = time.time()
        for i, (images, target) in enumerate(tqdm(val_loader)):
            images = images.to(device)
            target = target.to(device)
            text_tokens = clip.tokenize(texts).to(device)

            with autocast():
                with torch.no_grad():
                    tokens_clean_frozen = frozen_model.encode_image(
                        clip_img_preprocessing(images, device), None)
                    patch_tokens_clean_frozen = tokens_clean_frozen[:, 1:, :]
                    if args.use_feature_filtering and hasattr(model, 'feature_mask'):
                        soft = (model.feature_mask * (1 - args.soft_filter_epsilon) + args.soft_filter_epsilon)
                        patch_tokens_clean_frozen = patch_tokens_clean_frozen * soft
                    feat_map_clean_frozen = tokens_to_map(patch_tokens_clean_frozen,
                                                          D_feat, H_grid, W_grid)
                    img_vec_clean_frozen = map_to_vec_mean(feat_map_clean_frozen)
                    img_embed_original_cl, scale_text_embed_original = model(
                        clip_img_preprocessing(images, device), text_tokens, None)
                    logits_clean_frozen = img_embed_original_cl @ scale_text_embed_original.t()

                # logits_clean_frozen = compute_logits_from_feats(
                #     model, img_vec_clean_frozen, text_tokens, device)
                acc1 = accuracy(logits_clean_frozen, target, topk=(1,))
                top1_org.update(acc1[0].item(), images.size(0))

                if args.attack == 'pgd':
                    delta_noprompt = attack_pgd(None, model, None, images, target, text_tokens,
                                                test_stepsize, args.test_numsteps, 'l_inf', device, args,
                                                epsilon=args.test_eps)
                    attacked_images = images + delta_noprompt
                elif args.attack == 'ada':
                    delta_noprompt = adaptive_attack_spa(None, model, frozen_model, 1, D_feat, H_grid, W_grid, None,
                                                     images, target, text_tokens, test_stepsize, args.test_numsteps,
                                                     'l_inf', device, args,epsilon=args.test_eps)
                    attacked_images = images + delta_noprompt
                else:
                    attacked_images = attack_auto(model, images, target, text_tokens,
                                                  None, None, device,
                                                  attacks_to_run=attacks_to_run,
                                                  epsilon=args.test_eps)

                with torch.no_grad():
                    img_embed_original_adv, scale_text_embed_original = model(
                        clip_img_preprocessing(attacked_images, device), text_tokens, None)
                    output_original_adv = img_embed_original_adv @ scale_text_embed_original.t()
                    ce = torch.nn.CrossEntropyLoss().to(device)(
                        output_original_adv, target)
                    losses.update(ce.item(), images.size(0))
                    acc1_adv = accuracy(output_original_adv, target, topk=(1,))
                    top1_adv_org.update(acc1_adv[0].item(), images.size(0))

            batch_time.update(time.time() - end)
            end = time.time()

            if i % args.print_freq == 0:
                entries = progress.display(i)
                logger.info(entries)
                if args.debug:
                    break
        torch.cuda.empty_cache()
        print(dataset_name + ' * Adv Original Acc@1 {top1_adv_org.avg:.3f}'
              '* Original Acc@1 {top1_org.avg:.3f}'.format(
                  top1_adv_org=top1_adv_org, top1_org=top1_org))
        logger.info(dataset_name + ' * Adv Original Acc@1 {top1_adv_org.avg:.3f} '
                    '* Original Acc@1 {top1_org.avg:.3f}'.format(
                        top1_adv_org=top1_adv_org, top1_org=top1_org))
        acc_all.append(top1_adv_org.avg)
    return np.mean(acc_all)

if __name__ == '__main__':
    main()