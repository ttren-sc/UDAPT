import torch
import random
import warnings
import os
import time
from tqdm import tqdm, trange
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
from UDAPT_corr.utils import (MyDataset, trainTestSplit, preprocess, ProcessInputData)
from UDAPT_corr.evaluation import CCCscore, output_eval
from UDAPT_corr.model import AutoEncoder, Discriminator  # ← 统一从 model.py 导入

use_cuda = torch.cuda.is_available()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
warnings.filterwarnings("ignore")


def make_variable(tensor, volatile=False):
    if use_cuda:
        tensor = tensor.cuda()
    return Variable(tensor, volatile=volatile)


def reproducibility(seed=9):
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True


def gaussian_mmd(x, y, sigma=1.0):
    xx = torch.cdist(x, x)
    yy = torch.cdist(y, y)
    xy = torch.cdist(x, y)
    return torch.mean(torch.exp(-xx/(2*sigma))) + torch.mean(torch.exp(-yy/(2*sigma))) - 2*torch.mean(torch.exp(-xy/(2*sigma)))


def plot_curse(data, epochs, ylabel_="Train loss curse"):
    x = range(epochs)
    y = data
    plt.plot(x, y, '.-')
    plt.xlabel("Epochs")
    plt.ylabel(ylabel_)
    plt.savefig(f"loss_curse_{ylabel_.replace(' ', '_')}.png")
    plt.close()


# ===================== 早停器 =====================
class EarlyStopping_pre:
    def __init__(self, patience=15, min_epochs=30, min_delta=1e-4, mode="min"):
        self.patience = patience
        self.min_epochs = min_epochs
        self.min_delta = min_delta
        self.mode = mode
        self.best_score = float("inf") if mode == "min" else -float("inf")
        self.best_epoch = 0
        self.wait = 0
        self.stopped_epoch = 0

    def __call__(self, epoch, current_score):
        if epoch < self.min_epochs:
            return False
        improved = False
        if self.mode == "min":
            if current_score < self.best_score - self.min_delta:
                improved = True
        else:
            if current_score > self.best_score + self.min_delta:
                improved = True
        if improved:
            self.best_score = current_score
            self.best_epoch = epoch
            self.wait = 0
            return False
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                return True
        return False

class EarlyStoppingCCC:
    def __init__(self, patience=15, min_epochs=5, mode="max", verbose=True):
        self.patience = patience
        self.min_epochs = min_epochs
        self.mode = mode
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        # max：CCC越高越好；min：loss越低越好
        if self.mode == "max":
            self.score_func = lambda x: x
        else:
            self.score_func = lambda x: -x

    def __call__(self, current_metric, model, save_path, epoch):
        score = self.score_func(current_metric)
        # 前min_epochs轮不做早停判断
        if epoch < self.min_epochs:
            # 改成：
            self.best_score = score
            self._save_checkpoint(model, save_path, current_metric)
            return self.early_stop

        if self.best_score is None:
            self.best_score = score
            self._save_checkpoint(model, save_path, current_metric)
        elif score <= self.best_score:
            self.counter += 1
            if self.verbose:
                print(f"EarlyStoppingCCC counter: {self.counter}/{self.patience}, best CCC: {self.best_score:.4f}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self._save_checkpoint(model, save_path, current_metric)
            self.counter = 0
        return self.early_stop

    def _save_checkpoint(self, model, save_path, metric):
        if self.verbose:
            print(f"Save best ADDA model, current CCC={metric:.4f}, best={self.best_score:.4f}")
        torch.save(model.state_dict(), save_path)

# ===================== 原始 pre_train（不动） =====================
def pre_train(num_epochs, lr, save_step, autoencoder, train_loader, verbose=False):
    criterion_predict = nn.L1Loss()
    optimizer_autoencoder = torch.optim.Adam(autoencoder.parameters(), lr=lr)
    pred_loss = []
    recon_loss = []
    if use_cuda:
        autoencoder.cuda()
    for epoch in tqdm(range(num_epochs), desc="Pre-training"):
        for j, (data, pred) in enumerate(train_loader):
            autoencoder.train()
            data = make_variable(data)
            pred = make_variable(pred)
            optimizer_autoencoder.zero_grad()
            x_recon_src, feat_x, feat_x1, sigmatrix_x = autoencoder(data.float())
            loss_predict = criterion_predict(feat_x1, pred.float()) + criterion_predict(x_recon_src, data)
            loss_predict.backward()
            pred_loss.append(criterion_predict(feat_x1, pred.float()).cpu().detach().numpy())
            recon_loss.append(criterion_predict(x_recon_src, data).cpu().detach().numpy())
            optimizer_autoencoder.step()
    if verbose:
        plot_curse(pred_loss, len(pred_loss), "Train loss curse of predictor")
        plot_curse(recon_loss, len(recon_loss), "Train loss curse of reconstruction")
    return autoencoder


# ===================== 带早停的预训练 =====================
def pre_train_with_early_stopping(autoencoder, train_loader, val_loader,
                                  num_epochs, lr, patience, min_epochs,
                                  save_step=10, verbose=True,
                                  force_fixed_epochs=False):
    """
    force_fixed_epochs=True: 忽略早停，跑满 num_epochs
    """
    criterion = nn.L1Loss()
    optimizer = torch.optim.Adam(autoencoder.parameters(), lr=lr)
    if torch.cuda.is_available():
        autoencoder.cuda()
    autoencoder.train()

    early_stopper = EarlyStopping_pre(
        patience=patience, min_epochs=min_epochs, mode="min"
    )

    best_state = None
    best_val_loss = float("inf")
    actual_epoch = num_epochs

    for epoch in range(num_epochs):
        autoencoder.train()
        train_pred_losses = []
        train_recon_losses = []
        total_losses = []

        for batch_x, batch_y in train_loader:
            if torch.cuda.is_available():
                batch_x = batch_x.cuda().float()
                batch_y = batch_y.cuda().float()
            else:
                batch_x = batch_x.float()
                batch_y = batch_y.float()

            optimizer.zero_grad()
            x_recon_src, feat_x, feat_x1, sigmatrix_x = autoencoder(batch_x)

            loss_predict = criterion(feat_x1, batch_y)
            loss_recon = criterion(x_recon_src, batch_x)
            loss = loss_predict + loss_recon

            loss.backward()
            optimizer.step()

            train_pred_losses.append(loss_predict.item())
            train_recon_losses.append(loss_recon.item())
            total_losses.append(loss.item())

        avg_total = np.mean(total_losses)
        avg_pred = np.mean(train_pred_losses)
        avg_recon = np.mean(train_recon_losses)

        # ---- val ----
        if val_loader is not None:
            autoencoder.eval()
            val_pred_losses = []
            val_recon_losses = []
            with torch.no_grad():
                for batch_x, batch_y in val_loader:
                    if torch.cuda.is_available():
                        batch_x = batch_x.cuda().float()
                        batch_y = batch_y.cuda().float()
                    else:
                        batch_x = batch_x.float()
                        batch_y = batch_y.float()
                    x_recon, _, feat1, _ = autoencoder(batch_x)
                    v_loss_pred = criterion(feat1, batch_y)
                    v_loss_recon = criterion(x_recon, batch_x)
                    val_pred_losses.append(v_loss_pred.item())
                    val_recon_losses.append(v_loss_recon.item())
            avg_val_pred = np.mean(val_pred_losses)
            avg_val_recon = np.mean(val_recon_losses)
            avg_val_loss = avg_val_pred + avg_val_recon
            autoencoder.train()
        else:
            avg_val_loss = avg_total

        if verbose and (epoch % 10 == 0 or epoch == num_epochs - 1):
            print(f"  [Pre] Epoch {epoch+1:3d}/{num_epochs} | "
                  f"train_total={avg_total:.4f} (pred={avg_pred:.4f}, recon={avg_recon:.4f}) | "
                  f"val_total={avg_val_loss:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_state = {k: v.cpu().clone() if torch.cuda.is_available() else v.clone()
                          for k, v in autoencoder.state_dict().items()}

        if not force_fixed_epochs:
            if early_stopper(epoch, avg_val_loss):
                print(f"  [Pre] Early stopping at epoch {epoch+1}, "
                      f"best val_loss={best_val_loss:.4f} at epoch {early_stopper.best_epoch+1}")
                actual_epoch = epoch + 1
                break

    if best_state is not None:
        autoencoder.load_state_dict(best_state)

    return autoencoder, actual_epoch, best_val_loss

def train_adda_stable(num_epochs, lr, save_step, autoencoder, discriminator,
                         src_data_loader, tgt_data_loader,
                         alpha_predict=1.0, lambda_grl=0.01,
                         alpha_recon=1.0, k=4, patience=20,
                         val_loader=None, min_epochs=10,
                         force_fixed_epochs=False,
                         dynamic_lambda=True,    # ★ 动态λ开关
                         warmup_epochs=20):      # ★ warmup轮数
    """
    更新版 v3：
    - λ_GRL 动态：λ = λ_max * min(1, MMD_t/MMD_0) * min(1, epoch/warmup)
    - MMD 用整个 epoch 所有 batch 累积计算
    """
    import torch.nn as nn
    import torch.nn.functional as F
    from UDAPT_corr.udapt import gaussian_mmd, make_variable

    criterion_predict = nn.L1Loss()
    criterion_recon = nn.L1Loss()
    criterion_DA = nn.CrossEntropyLoss()

    use_cuda = torch.cuda.is_available()

    decoder_params = [p for n, p in autoencoder.named_parameters() if 'decoder' in n]
    encoder_params = [p for n, p in autoencoder.named_parameters() if 'encoder' in n]
    predicter_params = [p for n, p in autoencoder.named_parameters() if 'predicter' in n]

    optimizer_decoder = torch.optim.Adam(decoder_params, lr=lr)
    optimizer_encoder = torch.optim.Adam(encoder_params, lr=lr)
    optimizer_predicter = torch.optim.Adam(predicter_params, lr=lr)
    optimizer_discriminator = torch.optim.Adam(discriminator.parameters(), lr=lr)
    optimizer_encoder_dis = torch.optim.Adam(encoder_params, lr=lr)

    if use_cuda:
        autoencoder.cuda()
        discriminator.cuda()

    # ★ 计算初始 MMD
    init_mmd = 1.0  # 默认值
    if dynamic_lambda:
        autoencoder.eval()
        with torch.no_grad():
            src_batch = next(iter(src_data_loader))
            tgt_batch = next(iter(tgt_data_loader))
            src_x = make_variable(src_batch[0]).float()
            tgt_x = make_variable(tgt_batch[0]).float()
            _, feat_src_init, _, _ = autoencoder(src_x)
            _, feat_tgt_init, _, _ = autoencoder(tgt_x)
            init_mmd = gaussian_mmd(
                feat_src_init.view(feat_src_init.size(0), -1),
                feat_tgt_init.view(feat_tgt_init.size(0), -1)
            ).item()
        autoencoder.train()
        print(f"[ADDA-v3] Dynamic λ | λ_max={lambda_grl} | init_MMD={init_mmd:.6f} | warmup={warmup_epochs}ep")

    best_val_loss = float('inf')
    early_stop_counter = 0
    best_autoencoder_state = None
    mmd_list = []
    mmd_value_ref = init_mmd  # ★ 第一轮用 init_mmd

    for epoch in range(num_epochs):
        autoencoder.train()
        discriminator.train()
        ep_pred, ep_dom, ep_fake = [], [], []
        feat_src_all, feat_tgt_all = [], []

        # ★ 当前 epoch 的 λ
        if dynamic_lambda:
            mmd_ratio = min(1.0, mmd_value_ref / max(init_mmd, 1e-8))
            warmup_factor = min(1.0, (epoch + 1) / max(1, warmup_epochs))
            lambda_current = lambda_grl * mmd_ratio * warmup_factor
        else:
            lambda_current = lambda_grl

        for step, ((src_x, src_y), (tgt_x, _)) in enumerate(zip(src_data_loader, tgt_data_loader)):
            src_x = make_variable(src_x).float()
            tgt_x = make_variable(tgt_x).float()
            src_y = src_y.type(torch.FloatTensor).cuda() if use_cuda else src_y.type(torch.FloatTensor)

            # 步骤1：源域预测+重建
            optimizer_encoder.zero_grad()
            optimizer_predicter.zero_grad()
            optimizer_decoder.zero_grad()
            x_recon_src, feat_src, feat_src1, _ = autoencoder(src_x)
            predict_loss_src = criterion_predict(feat_src1, src_y)
            recon_loss_src = criterion_recon(x_recon_src, src_x)
            total_loss_src = alpha_predict * predict_loss_src + alpha_recon * recon_loss_src
            total_loss_src.backward()
            optimizer_encoder.step()
            optimizer_predicter.step()
            optimizer_decoder.step()

            # 步骤2：训练判别器
            discriminator.train()
            optimizer_discriminator.zero_grad()
            _, feat_tgt, feat_tgt1, _ = autoencoder(tgt_x)
            prob_src = F.softmax(feat_src1.detach(), dim=1)
            prob_tgt = F.softmax(feat_tgt1.detach(), dim=1)
            feat_concat = torch.cat((feat_src.detach(), feat_tgt.detach()), 0)
            prob_concat = torch.cat((prob_src, prob_tgt), 0)
            pred_concat = discriminator(feat_concat, prob_concat)
            label_src = make_variable(torch.ones(feat_src.size(0)).long())
            label_tgt = make_variable(torch.zeros(feat_tgt.size(0)).long())
            label_concat = torch.cat((label_src, label_tgt), 0)
            loss_discriminator = criterion_DA(pred_concat, label_concat)
            loss_discriminator.backward()
            optimizer_discriminator.step()

            # 步骤3：对抗训练（用 lambda_current）
            optimizer_encoder_dis.zero_grad()
            _, feat_tgt_adv, feat_tgt1_adv, _ = autoencoder(tgt_x)
            prob_tgt_adv = F.softmax(feat_tgt1_adv, dim=1)
            pred_tgt = discriminator(feat_tgt_adv, prob_tgt_adv)
            label_tgt_fake = make_variable(torch.ones(feat_tgt_adv.size(0)).long())
            loss_DA = criterion_DA(pred_tgt, label_tgt_fake)
            weighted_loss_DA = lambda_current * loss_DA  # ★ 动态λ
            weighted_loss_DA.backward()
            optimizer_encoder_dis.step()

            ep_pred.append(predict_loss_src.item())
            ep_dom.append(loss_discriminator.item())
            ep_fake.append(loss_DA.item())
            feat_src_all.append(feat_src.detach().cpu())
            feat_tgt_all.append(feat_tgt.detach().cpu())

        # MMD 计算
        # with torch.no_grad():
        #     feat_src_cat = torch.cat(feat_src_all, dim=0).view(len(feat_src_all), -1) if len(feat_src_all[0].shape) > 1 else torch.cat(feat_src_all, dim=0).view(torch.cat(feat_src_all, dim=0).size(0), -1)
        #     feat_tgt_cat = torch.cat(feat_tgt_all, dim=0).view(len(feat_tgt_all), -1) if len(feat_tgt_all[0].shape) > 1 else torch.cat(feat_tgt_all, dim=0).view(torch.cat(feat_tgt_all, dim=0).size(0), -1)
        #     # 简化写法：
        #     feat_src_cat = torch.cat(feat_src_all, dim=0).view(torch.cat(feat_src_all, dim=0).size(0), -1)
        #     feat_tgt_cat = torch.cat(feat_tgt_all, dim=0).view(torch.cat(feat_tgt_all, dim=0).size(0), -1)
        #     mmd_value = gaussian_mmd(feat_src_cat, feat_tgt_cat).item()
        #     mmd_list.append(mmd_value)
        #     mmd_value_ref = mmd_value  # ★ 更新供下轮使用

        with torch.no_grad():
            # 安全展平每个chunk再拼接（兼容最后一个batch样本数不同的情况）
            feat_src_parts = []
            for f in feat_src_all:
                if f.dim() > 2:
                    f = f.view(f.size(0), -1)
                feat_src_parts.append(f)
            feat_src_cat = torch.cat(feat_src_parts, dim=0)

            feat_tgt_parts = []
            for f in feat_tgt_all:
                if f.dim() > 2:
                    f = f.view(f.size(0), -1)
                feat_tgt_parts.append(f)
            feat_tgt_cat = torch.cat(feat_tgt_parts, dim=0)

            mmd_value = gaussian_mmd(feat_src_cat, feat_tgt_cat).item()
            mmd_list.append(mmd_value)
            mmd_value_ref = mmd_value  # ★ 更新供下轮使用

        avg_pred = np.mean(ep_pred)
        avg_dom = np.mean(ep_dom)
        avg_fake = np.mean(ep_fake)

        print(f"[ADDA-v3] Epoch {epoch + 1}/{num_epochs} | "
              f"Pred: {avg_pred:.4f} | Dom: {avg_dom:.4f} | DA: {avg_fake:.4f} | "
              f"λ: {lambda_current:.6f} | MMD: {mmd_value:.6f}")

        # 验证集早停（完全不变）
        if val_loader is not None:
            autoencoder.eval()
            val_loss = 0.0
            with torch.no_grad():
                for val_x, val_y in val_loader:
                    val_x = make_variable(val_x).float()
                    val_y = val_y.type(torch.FloatTensor).cuda() if use_cuda else val_y.type(torch.FloatTensor)
                    _, _, pred_val, _ = autoencoder(val_x)
                    val_loss += criterion_predict(pred_val, val_y).item()
            val_loss /= len(val_loader)
            autoencoder.train()

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                early_stop_counter = 0
                best_autoencoder_state = {k: v.cpu().clone() for k, v in autoencoder.state_dict().items()}
            else:
                early_stop_counter += 1

            print(f"  Val loss: {val_loss:.4f} | Best: {best_val_loss:.4f} | "
                  f"Patience: {early_stop_counter}/{patience}")

            if not force_fixed_epochs:
                if epoch + 1 >= min_epochs and early_stop_counter >= patience:
                    print(f"[ADDA-v3] Early stopping at epoch {epoch + 1}")
                    break

    if best_autoencoder_state is not None:
        autoencoder.load_state_dict(best_autoencoder_state)
        print(f"[ADDA-v3] Restored best model (val_loss={best_val_loss:.4f})")

    return autoencoder, discriminator

# ===================== 主训练流程 =====================
def train_model(train, train_y, test, test_y, n, k, shape=128, batch_size=128,
                seed=42, run=1, epoch_pre=150, epoch_fine=100,
                lr_pre=1e-4, lr_train=5e-6, lambda_grl=0.01,
                patience_pre=25, patience_fine=20, min_epochs=10, val_ratio=0.1,
                force_fixed_pre=False, force_fixed_fine=False,
                dropout_p=0.3, max_n=5, **kwargs):
    """
    主训练流程。支持 val_ratio=0 跳过验证集。
    验证集：从源域分层划分，剩余源域再送入trainTestSplit；
    验证集同时用于预训练、微调阶段早停；
    force_fixed 仅控制是否关闭早停，不删除验证集。
    """
    reproducibility(seed)

    if isinstance(train_y, pd.DataFrame):
        train_y = np.asarray(train_y)
    if isinstance(test_y, pd.DataFrame):
        test_y = np.asarray(test_y)

    n_target = test.shape[0]
    norm_type = 'ln' if n_target <= 32 else 'bn'
    print(f"[Info] Target domain samples: {n_target}, using norm_type='{norm_type}'")

    # ============ 验证集划分（分层划分，修复版） ============
    skip_val = (val_ratio is not None and val_ratio <= 0.0)
    val_dt = None
    val_y = None
    train_remain = train
    train_y_remain = train_y

    if not skip_val:
        min_train_for_val = max(2 * batch_size, int(batch_size / (1 - val_ratio)))
        if train.shape[0] > min_train_for_val:
            strat_labels = train_y.argmax(axis=1)
            # 分层划分，只有一类时自动关闭stratify
            strat = strat_labels if len(np.unique(strat_labels)) >= 2 else None
            train_idx, val_idx = train_test_split(
                np.arange(train.shape[0]),
                test_size=val_ratio,
                random_state=seed,
                stratify=strat
            )
            train_remain = train[train_idx]
            train_y_remain = train_y[train_idx]
            val_dt = train[val_idx]
            val_y = train_y[val_idx]
        else:
            print(f"[Warning] Training set too small ({train.shape[0]}) for validation split.")

    # 划分源域和预训练数据
    source_dt, pre_dt, source_prop, pre_prop = trainTestSplit(
        train_remain, train_y_remain, test.shape[0], seed=seed)

    print(f"Epoch pre: {epoch_pre}, Epoch fine: {epoch_fine}, Lambda GRL: {lambda_grl}")
    print(f"Pre-train: {'fixed epochs' if force_fixed_pre else 'early stopping'}, "
          f"Fine-tune: {'fixed epochs' if force_fixed_fine else 'early stopping'}")

    pre_data = MyDataset(pre_dt, pre_prop)
    pre_trainloader = DataLoader(pre_data, batch_size=batch_size, shuffle=True)

    autoencoder_me = AutoEncoder(n, shape=shape, k=k,
                                 norm_type=norm_type, dropout_p=dropout_p, max_n=max_n,)
    discriminator_me = Discriminator(shape=shape, k=k, hidden_dim=32,
                                     norm_type=norm_type, dropout_p=dropout_p)
    autoencoder_me.to(device)
    discriminator_me.to(device)

    # 预训练
    if force_fixed_pre:
        print("  [Pre] Running fixed-epoch pre-training...")
        autoencoder_me = pre_train(num_epochs=epoch_pre, lr=lr_pre, save_step=5,
                                   autoencoder=autoencoder_me,
                                   train_loader=pre_trainloader, verbose=False)
    else:
        val_loader_pre = None
        if val_dt is not None:
            val_data = MyDataset(val_dt, val_y)
            val_loader_pre = DataLoader(val_data, batch_size=batch_size, shuffle=False)
        autoencoder_me, actual_epoch_pre, best_val_loss_pre = pre_train_with_early_stopping(
            autoencoder=autoencoder_me,
            train_loader=pre_trainloader,
            val_loader=val_loader_pre,
            num_epochs=epoch_pre,
            lr=lr_pre,
            patience=patience_pre,
            min_epochs=min_epochs,
            verbose=True,
            force_fixed_epochs=force_fixed_pre
        )
        print(f"  [Pre] Completed {actual_epoch_pre} epochs, best val_loss={best_val_loss_pre:.4f}")

    # 微调数据加载器（transductive，全部目标样本对齐+预测）
    src_data = MyDataset(source_dt, source_prop)
    tgt_train = MyDataset(test, test_y)
    src_loader = DataLoader(src_data, batch_size=batch_size, shuffle=True)
    tgt_loader = DataLoader(tgt_train, batch_size=batch_size, shuffle=True)

    ft_val_loader = None
    if val_dt is not None:
        val_data = MyDataset(val_dt, val_y)
        ft_val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False)
        print(f"Validation set: {len(val_dt)} samples")

    autoencoder_me.state = "train"
    autoencoder_me, discriminator_me = train_adda_stable(
        num_epochs=epoch_fine,
        lr=lr_train,
        save_step=10,
        autoencoder=autoencoder_me,
        discriminator=discriminator_me,
        src_data_loader=src_loader,
        tgt_data_loader=tgt_loader,
        alpha_predict=1.0,
        lambda_grl=lambda_grl,
        alpha_recon=1.0,
        k=k,
        patience=patience_fine,
        min_epochs=min_epochs,
        val_loader=ft_val_loader,
        force_fixed_epochs=force_fixed_fine
    )

    return autoencoder_me, discriminator_me


# ===================== 预测接口 =====================
def predict(train_X, train_y, test_X, test_y, inter_genes, n, k, shape=128, batch_size=128,
            seed=42, run=1, epoch_pre=50, epoch_fine=30, lr_pre=1e-4, lr_train=5e-6,
            lambda_grl=0.001, inductive_ratio=None, patience=30, min_epochs=10,
            scratch_mode=False, use_validation=True, val_ratio=0.1,
            dropout_rate=0.3, batchnorm_momentum=0.1, leaky_relu_slope=0.01,
            force_fixed_pre=False, force_fixed_fine=False,
            dropout_p=0.3, max_n=5.0,
            transductive=None,):
    """
    预测接口（支持 Transductive / Inductive 双模式）。

    数据划分职责：
      - predict: 只负责切 test_X（inductive 模式下 adapt/eval 拆分）
      - train_model: 负责从 train_X 中做三路划分（val / pre / source）

    模式判断：
      transductive=True  → 强制 transductive（全部 test 参与训练+预测）
      transductive=False → 强制 inductive（需要 inductive_ratio < 1.0）
      transductive=None  → 由 inductive_ratio 决定
    """
    # ===================== 模式判定 =====================
    if transductive is True:
        mode = 'transductive'
    elif transductive is False:
        if inductive_ratio is None or inductive_ratio >= 1.0:
            raise ValueError("Inductive mode requires inductive_ratio < 1.0 (e.g., 0.7)")
        mode = 'inductive'
    else:
        if inductive_ratio is None or inductive_ratio >= 1.0 - 1e-9:
            mode = 'transductive'
        else:
            mode = 'inductive'

    print(f"[predict] Mode: {mode}")
    print(f"[predict] train_X: {train_X.shape}, test_X: {test_X.shape}")

    # ===================== Inductive 模式 =====================
    if mode == 'inductive':
        adapt_X, eval_X, adapt_y, eval_y = train_test_split(
            test_X, test_y, test_size=1 - inductive_ratio, random_state=seed)
        print(f"[predict] Inductive split: adapt={adapt_X.shape[0]}, eval={eval_X.shape[0]}")

        autoencoder_me, discriminator_me = train_model(
            train_X, train_y,
            adapt_X, adapt_y,
            n, k, shape, batch_size,
            seed=seed, run=run,
            epoch_pre=epoch_pre, epoch_fine=epoch_fine,
            lr_pre=lr_pre, lr_train=lr_train,
            lambda_grl=lambda_grl,
            patience=patience, min_epochs=min_epochs,
            val_ratio=val_ratio,
            force_fixed_pre=force_fixed_pre,
            force_fixed_fine=force_fixed_fine,
            dropout_p=dropout_p,
            max_n=max_n
        )

        autoencoder_me.eval()
        autoencoder_me.state = "test"
        data = torch.tensor(np.asarray(eval_X)).to(device).float()
        with torch.no_grad():
            _, _, z, sigmatrix = autoencoder_me(data)

        result_columns = eval_y.columns if isinstance(eval_y, pd.DataFrame) else [f'C{i}' for i in range(k)]
        target_result_df = pd.DataFrame(z.cpu().detach().numpy(), columns=result_columns)
        target_sigmatrix_df = pd.DataFrame(
            sigmatrix.cpu().detach().numpy(), columns=inter_genes, index=result_columns)

        print(f"[predict] Inductive done: {target_result_df.shape}")
        return target_result_df, target_sigmatrix_df

    # ===================== Transductive 模式 =====================
    else:
        print(f"[predict] Transductive: all {test_X.shape[0]} target samples")

        autoencoder_me, discriminator_me = train_model(
            train_X, train_y,
            test_X, test_y,
            n, k, shape, batch_size,
            seed=seed, run=run,
            epoch_pre=epoch_pre, epoch_fine=epoch_fine,
            lr_pre=lr_pre, lr_train=lr_train,
            lambda_grl=lambda_grl,
            patience=patience, min_epochs=min_epochs,
            val_ratio=val_ratio,
            force_fixed_pre=force_fixed_pre,
            force_fixed_fine=force_fixed_fine,
            dropout_p=dropout_p
        )

        autoencoder_me.eval()
        autoencoder_me.state = "test"
        data = torch.tensor(np.asarray(test_X)).to(device).float()
        with torch.no_grad():
            _, _, z, sigmatrix = autoencoder_me(data)

        result_columns = test_y.columns if isinstance(test_y, pd.DataFrame) else [f'C{i}' for i in range(k)]
        target_result_df = pd.DataFrame(z.cpu().detach().numpy(), columns=result_columns)
        target_sigmatrix_df = pd.DataFrame(
            sigmatrix.cpu().detach().numpy(), columns=inter_genes, index=result_columns)

        print(f"[predict] Transductive done: {target_result_df.shape}")
        return target_result_df, target_sigmatrix_df