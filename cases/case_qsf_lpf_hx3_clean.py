#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Repository case file for the public Computers & Geosciences reproducibility package.

Original working source provided by the authors and preserved here with an English
filename for repository clarity. Comments in the body may remain bilingual.

Case key: case_qsf_lpf_hx3_clean
Output file(s): Lorenz96_QSPF_LPF_cubic_clean.xlsx
"""

# -*- coding: utf-8 -*-

"""
本代码演示在 40维 Lorenz96 模型中：
  - 使用 x^3 + 噪声 的观测模型,
  - LPF 与 q-SPF (禁用BN、加数值防护) 对比同化效果,
  - 并在指定时刻加随机冲击，
  - 最后注入部分观测为异常值 (Outliers)。

同时根据上一段代码的风格，修改配色和绘图标记：
  - 真值(黑色方块, 实线),
  - LPF(荧光绿圆圈, 虚线),
  - q-SPF(红色倒三角, 点划线).

在绘图完成后，会将 0～T（共 T+1 个时刻）的
    tgrid, xTrue, Est_LPF, Est_QSPF
输出到 Excel 文件 “Lorenz96_QSPF_LPF_cubic_clean.xlsx” 保存。
"""

import numpy as np
import math, random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm
import pandas as pd  # 用于导出 Excel

##############################################################################
#  Part A: Q-SPF 相关代码 (禁用BN, 并做数值防护)
##############################################################################

# 全局缓存：用于离线保存 q-高斯样本
Q_GAUSS_BUF = None
Q_GAUSS_SIZE= 0

def sample_radius_q(d, alpha, q, Rmax=8.0, max_iter=30000):
    """
    从 Tsallis q-高斯的半径分布中做拒绝采样 (仅离线生成时大量使用)
    """
    def radial_pdf(r):
        return (r**(d-1)) * ((1.0 + alpha*r*r)**(-1.0/(q-1.0)))
    N_scan = 200
    dr = Rmax/(N_scan-1)
    f_max = 0.0
    for i in range(N_scan):
        rr = i*dr
        val = radial_pdf(rr)
        if val>f_max:
            f_max = val
    M = 1.2*f_max

    for _ in range(max_iter):
        rr = Rmax* random.random()
        pdf_val = radial_pdf(rr)
        u = random.random()
        if u <= pdf_val/M:
            return rr
    return None

def sample_q_gauss_once(batch_size, x_dim, q, device='cpu'):
    """
    单次采样 q-高斯向量 (batch_size 个) 并返回
    shape=(batch_size, x_dim)
    """
    alpha = (q-1.)/(3.-q)
    out_list = []
    for _ in range(batch_size):
        r = sample_radius_q(x_dim, alpha, q)
        if r is None:
            r = 0.0
        vec = torch.randn(x_dim)
        norm = vec.norm(p=2)
        if norm<1e-14:
            direction = vec
        else:
            direction = vec / norm
        x = r * direction
        out_list.append(x)
    out = torch.stack(out_list, dim=0).to(device)
    return out

def build_q_gauss_offline(total_num, x_dim, q, device='cpu', batch_partial=1000):
    """
    一次性生成 total_num 条 q-高斯样本, 存入全局Q_GAUSS_BUF
    """
    global Q_GAUSS_BUF, Q_GAUSS_SIZE
    big_list = []
    cur = 0
    while cur< total_num:
        part = min(batch_partial, total_num- cur)
        block = sample_q_gauss_once(part, x_dim, q, device=device)
        big_list.append(block.cpu())
        cur += part
    Q_GAUSS_BUF = torch.cat(big_list, dim=0)
    Q_GAUSS_SIZE= total_num
    print(f"[build_q_gauss_offline] Completed! shape={Q_GAUSS_BUF.shape}")

def sample_q_gauss_offline(batch_size, device='cpu'):
    """
    离线缓存中随机取 q-高斯样本 (不再做拒绝采样)
    """
    global Q_GAUSS_BUF, Q_GAUSS_SIZE
    idx = torch.randint(0, Q_GAUSS_SIZE, (batch_size,), device='cpu')
    return Q_GAUSS_BUF[idx].to(device)

def grad_log_q_gauss(x, q):
    """
    ∇_x log p_q(x) : 针对 q-高斯先验
    """
    alpha = (q-1.)/(3.-q)
    norm2 = torch.sum(x**2, dim=1, keepdim=True)
    denom = 1.0 + alpha*norm2
    c = 2.0* alpha/(q-1.)
    grad = - c* x/ denom.clamp_min(1e-30)
    return grad

def diffusion_coeff(t, sigma):
    """
    扩散系数: D(t)= sigma^t
    """
    return sigma**t

class GaussianFourierProjection(nn.Module):
    """
    对时间 t 做随机特征映射
    """
    def __init__(self, embed_dim, scale=30.):
        super().__init__()
        self.W= nn.Parameter(torch.randn(embed_dim//2)* scale, requires_grad=False)
    def forward(self, t):
        t_proj= t[:,None]* self.W[None,:]*2.* np.pi
        return torch.cat([torch.sin(t_proj), torch.cos(t_proj)], dim=-1)

class ScoreNet(nn.Module):
    """
    估计分数(Score)的网络
    - 禁用BN, 减少极端分布导致的数值异常
    - 两层隐藏, 每层200单元
    """
    def __init__(self, x_dim, hidden_depth=2, embed_dim=200, use_bn=False):
        super().__init__()
        self.x_dim= x_dim
        self.hidden_depth= hidden_depth
        self.embed_dim= embed_dim
        self.use_bn= use_bn

        self.embed= nn.Sequential(
            GaussianFourierProjection(embed_dim= embed_dim),
            nn.Linear(embed_dim, embed_dim)
        )
        self.input= nn.Linear(x_dim, embed_dim)
        self.fc_list= nn.ModuleList([
            nn.Linear(embed_dim, embed_dim) for _ in range(hidden_depth)
        ])
        self.output= nn.Linear(embed_dim, x_dim)

        # BN 不启用 (use_bn=False)
        self.act= lambda x: x* torch.sigmoid(x)

    def forward(self, x, t):
        emb_t= self.act(self.embed(t))
        h= self.input(x)
        for i in range(self.hidden_depth):
            tmp= self.fc_list[i](h)
            h= h + self.act(tmp) + emb_t
        out= self.output(h)
        return out

def loss_fn_qgauss(score_net, x, q, sigma_val=25.0, device='cpu'):
    """
    DSM with q-高斯噪声
    """
    eps=1e-5
    bsz= x.size(0)
    # 随机抽 t ∈(0,1)
    t_batch= torch.rand(bsz, device=device)*(1.-eps)+ eps

    # 从q-高斯离线缓存取噪声
    xi= sample_q_gauss_offline(bsz, device=device)
    g_t= (sigma_val** t_batch).clamp_min(1e-30)
    z_pert= x + g_t[:,None]* xi
    grad_p= grad_log_q_gauss(xi, q)
    score_true= grad_p/ g_t[:,None]  # 理论分数

    # 神经网络预测的分数
    score_pred= score_net(z_pert, t_batch)
    loss= torch.mean(torch.sum((score_pred- score_true)**2, dim=1))
    return loss

class MyDataset(Dataset):
    """
    简单封装，把 x_data 做成 PyTorch dataset
    """
    def __init__(self, arr):
        super().__init__()
        self.arr= arr
    def __len__(self):
        return self.arr.size(0)
    def __getitem__(self, idx):
        return self.arr[idx]

def train_qgauss(score_net, x_data, q_val=1.4, sigma_val=25.0,
                 lr=1e-4, batch_size=500, n_epochs=100,
                 device='cpu', print_interval=20,
                 grad_clip_val=1000.0):
    """
    训练 ScoreNet 的过程:
      - 学习率默认为 1e-4
      - 每次反向传播后对梯度做clip
    """
    ds= MyDataset(x_data)
    dl= DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt= Adam(score_net.parameters(), lr=lr)
    for ep in range(n_epochs):
        tot=0.; num=0
        for x in dl:
            x= x.to(device)
            l= loss_fn_qgauss(score_net, x, q_val, sigma_val, device=device)
            opt.zero_grad()
            l.backward()
            # 进行梯度裁剪
            nn.utils.clip_grad_norm_(score_net.parameters(), grad_clip_val)
            opt.step()
            tot+= l.item()* x.shape[0]
            num+= x.shape[0]
        if (ep+1)%print_interval==0:
            print(f"[Epoch {ep+1}/{n_epochs}]  loss= {tot/num:.6f}")

##############################################################################
# 观测模型: y = x^3 + 噪声 => 似然梯度带 clamp, 避免爆炸
##############################################################################
def my_likelihood_score_cubic(x, obs, sigma_obs=0.5):
    """
    y = x^3 + N(0, sigma^2)
    => grad = 3*x^2*(obs - x^3)/sigma^2
    => clamp 避免爆炸
    """
    if isinstance(obs, np.ndarray):
        obs_t= torch.tensor(obs, dtype=x.dtype, device=x.device)
    else:
        obs_t= obs
    grad_raw= 3.0 * (obs_t - x**3)* (x**2) / (sigma_obs**2)
    grad= torch.clamp(grad_raw, -1e4, 1e4)
    return grad

def Euler_Maruyama_sampler_q(score_net,
                             diffusion_coeff_fn,
                             q_val=1.4, sigma_val=25.0,
                             batch_size=64, x_dim=10,
                             num_steps=300, device='cpu',
                             score_likelihood=None,
                             damp_lik=0.1):
    """
    逆向SDE 采样 (Euler-Maruyama)
    1) 初始 x ~ q-高斯
    2) 给似然梯度乘 damp_lik, 避免一步拉太猛
    3) 每步检查 x 是否出现 NaN 或 Inf
    """
    with torch.no_grad():
        # 初始采样
        x= sample_q_gauss_offline(batch_size, device=device)
        time_steps= torch.linspace(1., 1e-3, num_steps, device=device)
        dt= time_steps[0]- time_steps[1]
        for ts in tqdm(time_steps, desc="Reverse-sampling"):
            if torch.isnan(x).any() or torch.isinf(x).any():
                print("[Warn] x has NaN/Inf during sampling => break.")
                break

            g_val= diffusion_coeff_fn(ts, sigma_val)
            sc= score_net(x, ts.repeat(batch_size))
            if score_likelihood is not None:
                sc_lik= score_likelihood(x)
                sc= sc + sc_lik*damp_lik

            drift= (g_val**2)* sc* dt
            x= x + drift + math.sqrt(dt)* g_val* torch.randn_like(x)

        if torch.isnan(x).any() or torch.isinf(x).any():
            print("[Error] Final x has NaN/Inf => SDE broke down.")
        return x

##############################################################################
#  Part B: 40维 Lorenz96 + LPF
##############################################################################

def SIR(weights):
    """
    Systematic Resampling
    """
    if np.sum(weights)!=1:
        weights = weights/np.sum(weights)
    N = len(weights)
    outIndex = np.zeros(N, dtype=int)
    w = np.cumsum(weights)
    Nbins = np.arange(N)/N + 0.5/N
    idx = 0
    for t in range(N):
        while Nbins[t] >= w[idx]:
            idx += 1
        outIndex[t] = idx
    return outIndex

def Indexswift(idx_in):
    """
    保持粒子多样性的小技巧
    """
    idx_out = -1*np.ones_like(idx_in)
    tmp_idx = idx_in.copy()
    for i in range(len(idx_out)):
        findpos = np.argwhere(tmp_idx==i)
        if len(findpos)!=0:
            idx_out[i] = i
            tmp_idx = np.delete(tmp_idx, findpos[0], axis=0)
    nil_idx = np.argwhere(idx_out==-1).flatten()
    idx_out[nil_idx] = tmp_idx
    return idx_out

def comp_cov_factor(z_in,c):
    """
    Gaspari-Cohn局地化函数
    """
    z=abs(z_in)
    if z<=c:
        r = z/c
        cov_factor=((( -0.25*r +0.5)*r +0.625)*r -5.0/3.0)*r**2 + 1.0
    elif z>=2.0*c:
        cov_factor=0.0
    else:
        r = z/c
        cov_factor = ((((r/12.0 -0.5)*r +0.625)*r +5.0/3.0)*r -5.0)*r + 4.0 - 2.0/(3.0*r)
    return cov_factor

def Rho(localP, size):
    """
    构造Toeplitz形式的局地相关矩阵 (length=size)
    """
    from scipy.linalg import toeplitz
    rho0 = np.zeros(size)
    for j in range(size):
        rho0[j] = comp_cov_factor(j,localP)
    Loc = toeplitz(rho0, rho0)
    return Loc

def h_operator_cubic(xbi):
    """
    观测算子: x^3
    xbi shape=(n, N) => 返回 shape=(n, N)
    """
    return np.power(xbi, 3.0)

def LPF(xbi, yo, R, ObsOp, LOC_MAT):
    """
    局地粒子滤波 (Dirac δ 粒子滤波)
    """
    n,N = xbi.shape
    m   = yo.shape[0]
    alpha = 1.2

    # 对局地化矩阵做一次 ObsOp
    LocM = ObsOp(LOC_MAT)

    xbio = xbi.copy()
    wo   = np.ones((n,N))
    w1   = np.zeros(N)

    hx  = ObsOp(xbi)
    hxo = ObsOp(xbio)

    for i in range(m):
        # 对预报粒子计算似然
        hxi = hx[i,:]
        r   = R[i,i]
        loc = LocM[i,:]*alpha
        for k in range(N):
            d1 = (yo[i]-hxi[k])/np.sqrt(2*r)
            wn = np.exp(-d1*d1)/np.sqrt(2*np.pi)
            w1[k] = (wn-1)*alpha + 1

        # 对同化前粒子也更新
        hxoi= hxo[i,:]
        for k in range(N):
            d2 = (yo[i]-hxoi[k])/np.sqrt(2*r)
            wn2= np.exp(-d2*d2)/np.sqrt(2*np.pi)
            wo[:,k] *= ((wn2-1)*loc + 1)

        # 归一化
        w1sum = np.sum(w1)
        w1 /= w1sum
        wosum = np.sum(wo, axis=1)
        for j in range(n):
            wo[j,:] /= wosum[j]

        # 后验均值与方差
        xb = np.zeros(n)
        for k2 in range(N):
            xb += wo[:,k2]*xbio[:,k2]
        var_b = np.zeros(n)
        for k2 in range(N):
            var_b += wo[:,k2]*(xbio[:,k2]- xb)**2 * N/(N-1)

        # 针对 w1 重采样
        idx = SIR(w1)
        idx = Indexswift(idx)

        # 在局地化范围内更新
        n0 = np.sum(loc>0)
        c  = N*(1 - loc[loc>0]) / loc[loc>0] / w1sum
        r1 = np.zeros(n0); r2 = np.zeros(n0)
        xbi_loc = xbi[loc>0,:]
        xb_loc  = xb[loc>0]
        var_b_loc = var_b[loc>0]

        for kk in range(N):
            r1 += ( xbi_loc[:, idx[kk]] - xb_loc + c*( xbi_loc[:,kk] - xb_loc) )**2
            r2 += ( (xbi_loc[:, idx[kk]]-xb_loc)/c + (xbi_loc[:,kk] - xb_loc) )**2
        r1 = np.sqrt((N-1)*var_b_loc / r1)
        r2 = np.sqrt((N-1)*var_b_loc / r2)

        xai = xbi.copy()
        row_mask = np.where(loc>0)[0]
        for kk in range(N):
            xai[row_mask,kk] = (
                xb_loc
                + r1*( xbi_loc[:, idx[kk]] - xb_loc)
                + r2*( xbi_loc[:,kk] - xb_loc)
            )

        # 再做一次修正
        pfm  = np.zeros(n0)
        for kk in range(N):
            pfm += xai[row_mask,kk]/N
        vs   = np.zeros(n0)
        for kk in range(N):
            vs += (xai[row_mask,kk] - pfm)**2/(N-1)

        correction = np.sqrt(var_b_loc)/np.sqrt(vs)
        for kk in range(N):
            xai[row_mask,kk] = xb_loc + (xai[row_mask,kk]-pfm)*correction

        xbi = xai.copy()

    return xbi

def Lorenz96(state, *args):
    """
    Lorenz96 模型, n=40
    """
    x = state
    F = args[0]
    n = len(x)
    f = np.zeros(n)
    for i in range(n):
        i_m2 = (i-2)%n
        i_m1 = (i-1)%n
        i_p1 = (i+1)%n
        f[i] = (x[i_p1]-x[i_m2])*x[i_m1] - x[i] + F
    return f

def RK4(rhs, state, dt, *args):
    """
    4阶龙格库塔积分
    """
    k1 = rhs(state, *args)
    k2 = rhs(state + k1*dt/2, *args)
    k3 = rhs(state + k2*dt/2, *args)
    k4 = rhs(state + k3*dt,   *args)
    return state + (dt/6)*(k1 + 2*k2+ 2*k3+ k4)


##############################################################################
#  主程序：示范 x^3 + 噪声观测，添加随机冲击，并注入异常值(Outliers)
##############################################################################

if __name__ == "__main__":
    # ========== 1. 随机种子 ========== 
    np.random.seed(123)
    torch.manual_seed(123)

    device = 'cpu'
    d = 40       # 40 维 Lorenz96
    F_value = 8.0
    dt = 0.05
    T = 100      # 这里设为 100, 便于演示冲击

    # ========== 2. 构造真实轨迹 xTrue ========== 
    x0_true = F_value*np.ones(d)
    x0_true[19]+= 0.1
    spinup_steps = 200
    for _ in range(spinup_steps):
        x0_true= RK4(Lorenz96, x0_true, dt, F_value)

    xTrue= np.zeros((T+1,d))
    xTrue[0,:]= x0_true.copy()
    for k in range(T):
        xTrue[k+1,:]= RK4(Lorenz96, xTrue[k,:], dt, F_value)

    # ---- 在指定时刻加“随机冲击” ----
    shock_scale= 5.0
    shock_times= [22, 42, 63]
    for st in shock_times:
        if st <= T:
            xTrue[st,:]+= np.random.normal(0, shock_scale, size=(d,))

    # ========== 3. 构造观测: y = x^3 + 噪声 ==========
    sigma_obs= 0.5
    Y_obs= xTrue**3 + np.random.randn(T+1,d)* sigma_obs

    # ========== 在此处注入观测异常值 (Outliers) ==========
    outlier_fraction = 0.0  # clean case for public reproducibility bundle
    num_outliers = int(outlier_fraction * (T+1) * d)
    Y_obs_flat = Y_obs.flatten()

    np.random.seed(2)
    outlier_indices = np.random.choice(len(Y_obs_flat), size=num_outliers, replace=False)
    large_noise_scale = 5
    Y_obs_flat[outlier_indices] += np.random.normal(0, large_noise_scale * sigma_obs, size=num_outliers)
    Y_obs = Y_obs_flat.reshape(T+1, d)
    # ========== 注入异常值完成 ==========

    # ========== 4. LPF 参数 (localP=3, 粒子数= 1000) ==========
    N_particles= 1000
    R_mat= (sigma_obs**2)* np.eye(d)
    localP= 3
    LocMat= Rho(localP, d)

    # ========== 5. q-SPF 参数 (q=1.4, sigma=25, K_sde=500) ==========
    q_val=1.4
    sigma_val=25.0
    K_sde= 500

    # 生成 q-高斯缓存
    build_q_gauss_offline(50000, x_dim=d, q=q_val, device='cpu')

    # 初始化 ScoreNet (禁用BN)
    score_prior= ScoreNet(x_dim=d, hidden_depth=2, embed_dim=200, use_bn=False).to(device)

    # ========== 6. LPF 初始粒子 (B0=1.8) ==========
    B0= 1.8
    xai_lpf=np.zeros((d, N_particles))
    for i in range(N_particles):
        xai_lpf[:,i]= xTrue[0,:] + np.random.normal(0, B0, size=(d,))

    # ========== 7. Q-SPF 初始训练数据 ==========
    sample_size_init= 1000
    x_init_list= []
    for _ in range(sample_size_init):
        x_init_list.append( xTrue[0,:] + np.random.normal(0, B0, size=(d,)) )
    x_init= torch.tensor(np.array(x_init_list), dtype=torch.float32, device=device)

    print("\n=== [1] 初次训练 ScoreNet ===")
    # 初次训练 ScoreNet
    train_qgauss(score_prior, x_init, q_val=q_val, sigma_val=sigma_val,
                 lr=1e-4, batch_size=500, n_epochs=50,
                 device=device, print_interval=10,
                 grad_clip_val=1000.0)

    Est_QSPF= np.zeros((T+1,d))
    Est_LPF = np.zeros((T+1,d))
    Est_QSPF[0,:]= xTrue[0,:].copy()
    Est_LPF[0,:] = xTrue[0,:].copy()

    # ========== 8. 主循环 ==========
    for k in range(T):
        print(f"\n=== Time step {k} -> {k+1} ===")
        obs_kplus1= Y_obs[k+1,:]

        # ------ (A) LPF ------
        for i in range(N_particles):
            xai_lpf[:,i]= RK4(Lorenz96, xai_lpf[:,i], dt, F_value)
        # 使用 x^3 作为观测算子
        xai_lpf= LPF(xai_lpf, obs_kplus1, R_mat, h_operator_cubic, LocMat)
        Est_LPF[k+1,:]= np.mean(xai_lpf, axis=1)

        # ------ (B) q-SPF ------
        def sc_lik_fn(xx):
            return my_likelihood_score_cubic(xx, obs_kplus1, sigma_obs=sigma_obs)

        batch_size_qspf= 2000
        x_post_samples= Euler_Maruyama_sampler_q(
            score_net= score_prior,
            diffusion_coeff_fn= diffusion_coeff,
            q_val= q_val, sigma_val= sigma_val,
            batch_size= batch_size_qspf, x_dim=d,
            num_steps= K_sde, device=device,
            score_likelihood= sc_lik_fn,
            damp_lik= 0.1
        )
        if torch.isnan(x_post_samples).any():
            print("[Error] x_post_samples has NaN => break loop.")
            break

        x_post_mean= torch.mean(x_post_samples, dim=0).cpu().numpy()
        Est_QSPF[k+1,:]= x_post_mean

        # 前向积分生成下个时刻的训练数据
        x_post_np= x_post_samples.cpu().numpy()
        x_prior_list= []
        for bidx in range(batch_size_qspf):
            x_fore= RK4(Lorenz96, x_post_np[bidx,:], dt, F_value)
            x_prior_list.append(x_fore)
        x_prior_batch= torch.tensor(np.array(x_prior_list), dtype=torch.float32, device=device)

        print(f"Re-train ScoreNet at step {k} ...")
        train_qgauss(score_prior, x_prior_batch,
                     q_val=q_val, sigma_val=sigma_val,
                     lr=1e-5, batch_size=500, n_epochs=20,
                     device=device, print_interval=5,
                     grad_clip_val=500.0)

    # ========== 9. 绘图对比 ==========
    matplotlib.rcParams['font.family']= 'Times New Roman'
    matplotlib.rcParams['font.size']  = 14

    # 仅演示 x[0], x[19], x[38]
    idx_list= [0,19,38]
    # 将 0--T 映射到 0--1
    tgrid= np.linspace(0,1,T+1)

    plt.figure(figsize=(8,10), dpi=150)
    for i, idx in enumerate(idx_list):
        plt.subplot(len(idx_list),1,i+1)
        # 真值：黑色实线+方块
        plt.plot(tgrid, xTrue[:, idx], color='k', marker='s',
                 lw=1.2, ms=4, label='Real State')
        # LPF：荧光绿虚线+圆圈
        plt.plot(tgrid, Est_LPF[:, idx], color='lime', linestyle='--', marker='o',
                 lw=1.2, ms=4, label='LPF Estimated')
        # q-SPF：红色点划线+倒三角
        plt.plot(tgrid, Est_QSPF[:, idx], color='red', linestyle='-.', marker='v',
                 lw=1.2, ms=4, label='q-SPF Estimated')

        # 指定时刻冲击的竖线
        shock_positions= np.array([22,42,63])/T
        for sp in shock_positions:
            plt.axvline(x=sp, color='gray', linestyle=':', linewidth=1.0)

        minv = min(xTrue[:,idx].min(), Est_LPF[:,idx].min(), Est_QSPF[:,idx].min()) - 5
        maxv = max(xTrue[:,idx].max(), Est_LPF[:,idx].max(), Est_QSPF[:,idx].max()) + 5
        plt.ylim([minv, maxv])

        if i==0:
            plt.title("Comparison of LPF vs q-SPF vs True (y = x^3 + outliers)", fontsize=16)
        plt.ylabel(f"x[{idx+1}]", fontsize=14)
        if i==len(idx_list)-1:
            plt.xlabel("Time", fontsize=14)

        plt.legend(fontsize=12, loc='best')

    plt.tight_layout()
    plt.show()

    # ========== 10. 将结果导出到 Excel ==========
    # 包含 (T+1) 行，列为:
    #   [Time, RealState_1,...,RealState_40, LPF_1,...,LPF_40, QSPF_1,...,QSPF_40]
    all_data = np.column_stack([
        tgrid,
        xTrue,     # shape=(T+1, d)
        Est_LPF,   # shape=(T+1, d)
        Est_QSPF   # shape=(T+1, d)
    ])
    col_names = ( ["Time"] 
                + [f"RealState_{i+1}" for i in range(d)]
                + [f"LPF_{i+1}"       for i in range(d)]
                + [f"QSPF_{i+1}"      for i in range(d)] )
    df = pd.DataFrame(all_data, columns=col_names)
    df.to_excel("Lorenz96_QSPF_LPF_cubic_clean.xlsx", index=False)
    print("\n已将结果(含Outliers)导出至：Lorenz96_QSPF_LPF_cubic_clean.xlsx\n")
    print("Done! Check results with random shock at steps 22,42,63 and 20% outliers.")
