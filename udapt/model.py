import torch
import random
import warnings
import numpy as np
from torch import nn
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings("ignore")


def get_norm_layer(norm_type, num_features):
    """根据 norm_type 返回对应的归一化层"""
    if norm_type == 'bn':
        return nn.BatchNorm1d(num_features)
    elif norm_type == 'ln':
        return nn.LayerNorm(num_features)
    else:
        raise ValueError(f"Unsupported norm_type: {norm_type}")


class AutoEncoder(nn.Module):
    def __init__(self, idm, shape, k, norm_type='bn', dropout_p=0.3, max_n=5):
        """
        norm_type: 'bn' (BatchNorm) 或 'ln' (LayerNorm)
        dropout_p: Dropout 概率，默认 0.3
        """
        super().__init__()
        self.name = 'ae'
        self.state = 'train'  # or 'test'
        self.inputdim = idm
        self.shape = shape
        self.norm_type = norm_type
        self.dropout_p = dropout_p
        self.max_n = max_n

        self.encoder = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(self.inputdim, 512),
            nn.CELU(),
            get_norm_layer(norm_type, 512),

            nn.Dropout(p=dropout_p),
            nn.Linear(512, 256),
            nn.CELU(),
            get_norm_layer(norm_type, 256),

            nn.Dropout(p=dropout_p),
            nn.Linear(256, 128),
            nn.CELU(),
            get_norm_layer(norm_type, 128)
        )

        self.predicter = nn.Sequential(
            nn.Linear(128, 64),
            nn.CELU(),
            get_norm_layer(norm_type, 64),
            # predicter 不加 Dropout（保持原设计，预测头不宜过度正则化）
            nn.Linear(64, k)
        )

        self.decoder = nn.Sequential(
            nn.Linear(k, 64, bias=False),
            nn.Linear(64, 128, bias=False),
            nn.Linear(128, 256, bias=False),
            nn.Linear(256, 512, bias=False),
            nn.Linear(512, self.inputdim, bias=False)
        )

    def encode(self, x):
        return self.encoder(x)

    def predict(self, y):
        return self.predicter(y)

    def decode(self, z):
        return self.decoder(z)

    def refraction(self, x):
        x_sum = torch.sum(x, dim=1, keepdim=True)
        x_sum = torch.clamp(x_sum, min=1e-8)
        return x / x_sum

    def sigmatrix(self):
        w0 = (self.decoder[0].weight.T)
        w1 = (self.decoder[1].weight.T)
        w2 = (self.decoder[2].weight.T)
        w3 = (self.decoder[3].weight.T)
        w4 = (self.decoder[4].weight.T)
        w01 = (torch.mm(w0, w1))
        w02 = (torch.mm(w01, w2))
        w03 = (torch.mm(w02, w3))
        w04 = (torch.mm(w03, w4))
        return F.hardtanh(w04, 0, 1)

    def forward(self, x):
        sigmatrix = self.sigmatrix()
        z_dis = self.encode(x)
        z = self.predict(z_dis)

        z = F.hardtanh(z, 0, 1)
        # if self.state == 'test':
        #     z = self.refraction(z)

        # if self.state == 'train':
        #     pass
        # elif self.state == 'test':
        #     z = F.relu(z)
        #     z = self.refraction(z)

        # ★ 训练时：relu + clamp(上限1)，保证有界且梯度不消失
        # z = torch.clamp(F.softplus(z), min=0, max=self.max_n)  # 防止极端值
        # z = torch.clamp(F.softplus(z, beta=2.0), max=1.0)

        # ★ 测试时：额外归一化
        if self.state == 'test':
            z = self.refraction(z)

        x_recon = torch.mm(z, sigmatrix)
        return x_recon, z_dis, z, sigmatrix


class Discriminator(nn.Module):
    def __init__(self, shape, k, hidden_dim=32, norm_type='bn', dropout_p=0.3):
        """
        norm_type: 'bn' (BatchNorm) 或 'ln' (LayerNorm)
        dropout_p: Dropout 概率，默认 0.3，与 AutoEncoder 统一控制
        """
        super().__init__()
        self.norm_type = norm_type
        input_dim = shape + k

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        if norm_type == 'bn':
            self.norm1 = nn.BatchNorm1d(hidden_dim)
        else:
            self.norm1 = nn.LayerNorm(hidden_dim)
        self.elu = nn.ELU()
        self.drop = nn.Dropout(dropout_p)
        self.fc2 = nn.Linear(hidden_dim, 2)

    def forward(self, feat, prob):
        x = torch.cat([feat, prob], dim=1)
        x = self.fc1(x)
        x = self.norm1(x)
        x = self.elu(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x


class Discriminator_old(nn.Module):
    def __init__(self, shape, k, hidden_dim=32, norm_type='bn', dropout_p=0.3):
        """
        norm_type: 'bn' (BatchNorm) 或 'ln' (LayerNorm)
        dropout_p: Dropout 概率，默认 0.3，与 AutoEncoder 统一控制
        """
        super().__init__()
        self.norm_type = norm_type
        input_dim = shape

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        if norm_type == 'bn':
            self.norm1 = nn.BatchNorm1d(hidden_dim)
        else:
            self.norm1 = nn.LayerNorm(hidden_dim)
        self.elu = nn.ELU()
        self.drop = nn.Dropout(dropout_p)
        self.fc2 = nn.Linear(hidden_dim, 2)

    def forward(self, feat):
        x = self.fc1(feat)
        x = self.norm1(x)
        x = self.elu(x)
        x = self.drop(x)
        x = self.fc2(x)
        return x