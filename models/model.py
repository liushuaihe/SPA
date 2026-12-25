import torch
import json
from torch import nn
import numpy as np
import os
IMAGENET_MEAN = (0.48145466, 0.4578275, 0.40821073)
IMAGENET_STD = (0.26862954, 0.26130258, 0.27577711)

mu = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
std = torch.tensor(IMAGENET_STD).view(3, 1, 1)

# ==================== 在 models/model.py 文件末尾添加 ====================

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeaturePurifier3D(nn.Module):
    """
    完整版特征净化器 - 针对 [batch, 64, 512] 形状

    功能：将对抗样本的特征映射回干净样本的特征空间
    """

    def __init__(self, feature_dim=512, hidden_dim=1024, num_layers=3,
                 purify_mode='cls_only', use_attention=True):
        """
        Args:
            feature_dim: 特征维度 (512 for ViT-B/32, 768 for ViT-B/16)
            hidden_dim: 隐藏层维度
            num_layers: MLP层数
            purify_mode: 净化模式
                - 'cls_only': 只净化CLS token (推荐，最快)
                - 'all_tokens': 净化所有tokens
                - 'cls_and_patches': 净化CLS和patch tokens
            use_attention: 是否使用self-attention
        """
        super().__init__()
        self.purify_mode = purify_mode
        self.use_attention = use_attention
        self.feature_dim = feature_dim

        # MLP净化网络
        mlp_layers = []

        # 输入层
        mlp_layers.append(nn.Linear(feature_dim, hidden_dim))
        mlp_layers.append(nn.LayerNorm(hidden_dim))
        mlp_layers.append(nn.GELU())
        mlp_layers.append(nn.Dropout(0.1))

        # 中间层
        for _ in range(num_layers - 2):
            mlp_layers.append(nn.Linear(hidden_dim, hidden_dim))
            mlp_layers.append(nn.LayerNorm(hidden_dim))
            mlp_layers.append(nn.GELU())
            mlp_layers.append(nn.Dropout(0.1))

        # 输出层
        mlp_layers.append(nn.Linear(hidden_dim, feature_dim))

        self.purifier_mlp = nn.Sequential(*mlp_layers)

        # Self-Attention层
        if use_attention:
            self.self_attn = nn.MultiheadAttention(
                feature_dim,
                num_heads=8,
                dropout=0.1,
                batch_first=True
            )
            self.attn_norm = nn.LayerNorm(feature_dim)
            self.ffn = nn.Sequential(
                nn.Linear(feature_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(0.1),
                nn.Linear(hidden_dim, feature_dim),
                nn.Dropout(0.1)
            )
            self.ffn_norm = nn.LayerNorm(feature_dim)

        # 可学习的融合参数
        self.alpha = nn.Parameter(torch.tensor(0.3))

        print(f"FeaturePurifier3D initialized:")
        print(f"  - Feature dim: {feature_dim}")
        print(f"  - Hidden dim: {hidden_dim}")
        print(f"  - Num layers: {num_layers}")
        print(f"  - Purify mode: {purify_mode}")
        print(f"  - Use attention: {use_attention}")

    def forward(self, img_embed):
        """
        Args:
            img_embed: [batch, num_tokens, feature_dim]
                      例如 [50, 64, 512]

        Returns:
            purified_embed: [batch, num_tokens, feature_dim]
        """
        if len(img_embed.shape) == 2:
            # 2D输入 [batch, dim]，添加token维度
            img_embed = img_embed.unsqueeze(1)  # [batch, 1, dim]
            output = self._forward_3d(img_embed)
            return output.squeeze(1)  # [batch, dim]
        else:
            return self._forward_3d(img_embed)

    def _forward_3d(self, img_embed):
        """处理3D输入"""
        batch_size, num_tokens, feature_dim = img_embed.shape

        if self.purify_mode == 'cls_only':
            # 只净化第0个token (CLS)
            cls_token = img_embed[:, 0:1, :]  # [batch, 1, dim]
            purified_cls = self._purify_tokens(cls_token)

            # 拼接回去
            purified_embed = torch.cat([
                purified_cls,
                img_embed[:, 1:, :]
            ], dim=1)

        elif self.purify_mode == 'all_tokens':
            # 净化所有tokens
            purified_embed = self._purify_tokens(img_embed)

        elif self.purify_mode == 'cls_and_patches':
            # 假设结构: [CLS, Prompts, Patches]
            # 需要根据实际prompt长度调整
            num_prompt_tokens = 14  # 根据add_prompter的设置

            cls_token = img_embed[:, 0:1, :]
            prompt_tokens = img_embed[:, 1:num_prompt_tokens + 1, :]
            patch_tokens = img_embed[:, num_prompt_tokens + 1:, :]

            # 只净化CLS和patches
            purified_cls = self._purify_tokens(cls_token)
            purified_patches = self._purify_tokens(patch_tokens)

            purified_embed = torch.cat([
                purified_cls,
                prompt_tokens,  # prompts保持不变
                purified_patches
            ], dim=1)

        return purified_embed

    def _purify_tokens(self, tokens):
        """
        实际的净化操作
        Args:
            tokens: [batch, num_tokens, feature_dim]
        """
        # Self-Attention (如果启用)
        if self.use_attention:
            # 自注意力
            attn_out, _ = self.self_attn(tokens, tokens, tokens)
            tokens = self.attn_norm(tokens + attn_out)

            # FFN
            ffn_out = self.ffn(tokens)
            tokens = self.ffn_norm(tokens + ffn_out)

        # MLP Purification
        batch_size, num_tokens, feature_dim = tokens.shape

        # Reshape: [batch*num_tokens, feature_dim]
        tokens_flat = tokens.reshape(-1, feature_dim)

        # 通过MLP
        delta = self.purifier_mlp(tokens_flat)

        # Reshape back
        delta = delta.reshape(batch_size, num_tokens, feature_dim)

        # 残差连接（可学习的alpha）
        alpha = torch.sigmoid(self.alpha)
        purified = alpha * tokens + (1 - alpha) * delta

        # L2归一化
        purified = purified / (purified.norm(dim=-1, keepdim=True) + 1e-8)

        return purified

    def get_alpha(self):
        """获取当前的融合系数"""
        return torch.sigmoid(self.alpha).item()


# 修改 multiGPU_CLIP 函数以支持净化器
def multiGPU_CLIP_with_purifier(clip_model, images, text_tokens, target, device,
                                prompt_token=None, feature_purifier=None,
                                return_features=False):
    """
    带净化器的CLIP前向传播

    Args:
        feature_purifier: FeaturePurifier3D实例
        return_features: 是否返回特征（用于训练净化器）
    """
    if prompt_token is not None:
        bs = images.size(0)
        prompt_token = prompt_token.repeat(bs, 1, 1)

    if text_tokens.size()[0] == 1000:
        "Processing ImageNet"
        img_embed = clip_model.encode_image(images, prompt_token)[:, 0, :]
        img_embed = img_embed / img_embed.norm(dim=-1, keepdim=True)

        # 净化特征
        if feature_purifier is not None:
            img_embed_purified = feature_purifier(img_embed)
        else:
            img_embed_purified = img_embed

        text_features = imagenet_text_features(clip_model, text_tokens).to(device)
        scale_text_embed = clip_model.logit_scale.exp() * text_features

    else:
        img_embed, scale_text_embed = clip_model(images, text_tokens, prompt_token)
        # img_embed: [batch, 64, 512]

        # 净化特征
        if feature_purifier is not None:
            img_embed_purified = feature_purifier(img_embed)
        else:
            img_embed_purified = img_embed

    logits_per_image = img_embed_purified @ scale_text_embed.t()
    logits_per_text = scale_text_embed @ img_embed_purified.t()

    if return_features:
        return logits_per_image, logits_per_text, scale_text_embed, img_embed_purified, img_embed
    else:
        return logits_per_image, logits_per_text, scale_text_embed




def normalize(X,device):
    return (X - mu.cuda(device)) / std.cuda(device)

def clip_img_preprocessing(X,device):
    img_size = 224
    # X =torch.nn.functional.interpolate(X, size=(img_size, img_size), mode='bicubic').cuda(device)
    X =torch.nn.functional.upsample(X, size=(img_size, img_size), mode='bicubic').cuda(device)
    X = normalize(X,device)
    return X

def create_logits(x1, x2, logit_scale):
    x1 = x1 / x1.norm(dim=-1, keepdim=True)
    x2 = x2 / x2.norm(dim=-1, keepdim=True)
    # cosine similarity as logits
    logits_per_x1 = logit_scale * x1 @ x2.t()
    logits_per_x2 = logit_scale * x2 @ x1.t()
    return logits_per_x1, logits_per_x2

def multiGPU_CLIP_image_logits(images, model, text_tokens,target, device, prompter=None, add_prompter=None):
    image_tokens = clip_img_preprocessing(images, device)
    prompt_token = None if add_prompter is None else add_prompter()
    if prompter is not None:
        image_tokens = prompter(image_tokens)
    return multiGPU_CLIP(model, image_tokens, text_tokens, target, device, prompt_token=prompt_token)[0]


#


def multiGPU_CLIP(clip_model, images, text_tokens, target, device, prompt_token=None):
    if prompt_token is not None:
        bs = images.size(0)
        prompt_token = prompt_token.repeat(bs, 1, 1)
    if text_tokens.size()[0] == 1000:
        "Processing ImageNet"
        img_embed = clip_model.encode_image(images, prompt_token)[:,0,:]
        img_embed = img_embed / img_embed.norm(dim=-1, keepdim=True)

        text_features = imagenet_text_features(clip_model, text_tokens).to(device)
        scale_text_embed = clip_model.logit_scale.exp() * text_features
        # print('yes')
    else:
        # print('yes')

        img_embed, scale_text_embed = clip_model(images, text_tokens, prompt_token)#torch.Size([50, 64, 512]),torch.Size([10, 512])
        # text_features = clip_model.encode_text(text_tokens)#torch.Size([100, 77])


    logits_per_image = img_embed @ scale_text_embed.t()
    logits_per_text = scale_text_embed @ img_embed.t()
    return logits_per_image, logits_per_text, scale_text_embed# text_features[target,:]

def imagenet_text_features(clip_model, text_tokens):
    """Insufficient memory, save memory"""
    dir="./save/imagenet"
    if os.path.exists(dir) is False:
        """save"""
        os.makedirs(dir)
        for i in range(1,11):
            text_features = clip_model.encode_text(text_tokens[100*i-100:100*i,:])
            text_features = text_features.cpu().detach().numpy().tolist()
            file_path = f"text_features_{i}.json"
            with open(dir + str("/"+file_path), "w") as file:
                json.dump(text_features, file)
    """read"""
    text_features=[]
    for i in range(1, 11):
        file_path = f"text_features_{i}.json"
        with open(dir + str("/"+file_path), "r") as file:
            for line in file:
                loaded_data = json.loads(line)
                text_features.extend(loaded_data)
    text_features = torch.tensor(text_features, dtype=torch.float16)
    text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features