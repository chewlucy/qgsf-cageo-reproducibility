#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Repository case file for the public Computers & Geosciences reproducibility package.

Original working source provided by the authors and preserved here with an English
filename for repository clarity. Comments in the body may remain bilingual.

Case key: case_qsf_lpf_hx_clean
Output file(s): Lorenz96_QSPF_LPF_results.xlsx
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
import pandas as pd  # 用於導出Excel

##############################################################################
#  Part A: Q-SPF相關代碼 (合併自第一段), 並將維度改為d=40
##############################################################################

# 全局緩存: 用於離線保存預生成的 q-高斯樣本
Q_GAUSS_BUF = None  # 全局變量
Q_GAUSS_SIZE = 0    # 用於記錄離線採樣的總條數

def sample_radius_q(d, alpha, q, Rmax=8.0, max_iter=30000):
    """
    從 Tsallis q-高斯的半徑分佈中做拒絕採樣（只在離線構建階段大量使用）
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
        x = r* direction
        out_list.append(x)
    out = torch.stack(out_list, dim=0).to(device)
    return out

def build_q_gauss_offline(total_num, x_dim, q, device='cpu', batch_partial=1000):
    """
    一次性生成 total_num 條 q-高斯樣本, 存入全局 Q_GAUSS_BUF
    """
    global Q_GAUSS_BUF, Q_GAUSS_SIZE
    big_list = []
    cur = 0
    while cur< total_num:
        part = min(batch_partial, total_num- cur)
        block = sample_q_gauss_once(part, x_dim, q, device=device)
        big_list.append(block.cpu())
        cur+= part
    Q_GAUSS_BUF = torch.cat(big_list, dim=0)  # shape=(total_num, x_dim)
    Q_GAUSS_SIZE = total_num
    print(f"[build_q_gauss_offline] Completed! shape={Q_GAUSS_BUF.shape}")

def sample_q_gauss_offline(batch_size, device='cpu'):
    """
    離線緩存中隨機取 q-高斯樣本
    """
    global Q_GAUSS_BUF, Q_GAUSS_SIZE
    idx = torch.randint(0, Q_GAUSS_SIZE, (batch_size,), device='cpu')
    return Q_GAUSS_BUF[idx].to(device)

def grad_log_q_gauss(x, q):
    """
    ∇_x log p_q(x)
    """
    alpha = (q-1.)/(3.-q)
    norm2 = torch.sum(x**2, dim=1, keepdim=True)
    denom = 1.0 + alpha*norm2
    c = 2.0* alpha/(q-1.)
    grad = - c* x/ denom.clamp_min(1e-30)
    return grad

def diffusion_coeff(t, sigma):
    """
    擴散係數 D(t) = sigma^t
    """
    return sigma**t

class GaussianFourierProjection(nn.Module):
    """
    對時間 t 做高斯隨機特徵映射
    """
    def __init__(self, embed_dim, scale=30.):
        super().__init__()
        self.W= nn.Parameter(torch.randn(embed_dim//2)* scale, requires_grad=False)
    def forward(self, t):
        t_proj= t[:,None]* self.W[None,:]* 2.* np.pi
        return torch.cat([torch.sin(t_proj), torch.cos(t_proj)], dim=-1)

class ScoreNet(nn.Module):
    """
    用於逼近分數（score）的2層網路, 每層200隱藏單元
    """
    def __init__(self, x_dim, hidden_depth=2, embed_dim=200, use_bn=True):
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

        if use_bn:
            self.bn_list= nn.ModuleList([
                nn.BatchNorm1d(embed_dim) for _ in range(hidden_depth)
            ])
        self.act= lambda x: x* torch.sigmoid(x)

    def forward(self, x, t):
        emb_t= self.act(self.embed(t))
        h= self.input(x)
        for i in range(self.hidden_depth):
            tmp= self.fc_list[i](h)
            h= h+ self.act(tmp) + emb_t
            if self.use_bn:
                h= self.bn_list[i](h)
        out= self.output(h)
        return out

def loss_fn_qgauss(score_net, x, q, sigma_val=25.0, device='cpu'):
    """
    DSM (Denoising Score Matching) with q-高斯噪聲。
     1) t ~ Uniform(0,1)
     2) xi ~ q-高斯
     3) z_pert = x + sigma^t * xi
     4) score_true = (∇_x log p_q(xi)) / sigma^t
     5) 最小化 MSE
    """
    eps=1e-5
    bsz= x.size(0)
    t_batch= torch.rand(bsz, device=device)*(1.-eps)+ eps

    xi= sample_q_gauss_offline(bsz, device=device)
    g_t= (sigma_val** t_batch).clamp_min(1e-30)
    z_pert= x + g_t[:,None]* xi
    grad_p= grad_log_q_gauss(xi, q)
    score_true= grad_p/ g_t[:,None]

    score_pred= score_net(z_pert, t_batch)
    loss= torch.mean(torch.sum((score_pred- score_true)**2, dim=1))
    return loss

class MyDataset(Dataset):
    def __init__(self, arr):
        super().__init__()
        self.arr= arr
    def __len__(self):
        return self.arr.size(0)
    def __getitem__(self, idx):
        return self.arr[idx]

def train_qgauss(score_net, x_data, q_val=1.4, sigma_val=25.0,
                 lr=1e-3, batch_size=1000, n_epochs=500,
                 device='cpu', print_interval=100):
    """
    訓練score網路：DSM + q-高斯噪聲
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
            opt.step()
            tot+= l.item()* x.shape[0]
            num+= x.shape[0]
        if (ep+1)% print_interval==0:
            print(f"[Epoch {ep+1}/{n_epochs}]  loss= {tot/num:.6f}")

def my_likelihood_score(x, obs, sigma_obs=0.5):
    """
    觀測似然的梯度項: ∇_x log p(y|x) ~ (y - x) / (sigma_obs^2)
    """
    if isinstance(obs, np.ndarray):
        obs_t= torch.tensor(obs, dtype=x.dtype, device=x.device)
    else:
        obs_t= obs
    return (obs_t- x)/ (sigma_obs**2)

def Euler_Maruyama_sampler_q(score_net,
                             diffusion_coeff_fn,
                             q_val=1.4, sigma_val=25.0,
                             batch_size=64, x_dim=10,
                             num_steps=300, device='cpu',
                             score_likelihood=None):
    """
    逆向SDE採樣 (Euler-Maruyama)
    """
    with torch.no_grad():
        # 初始從 q-高斯離線樣本抽取
        x= sample_q_gauss_offline(batch_size, device=device)
        time_steps= torch.linspace(1., 1e-3, num_steps, device=device)
        dt= time_steps[0]- time_steps[1]
        for ts in tqdm(time_steps, desc="Reverse-sampling"):
            g_val= diffusion_coeff_fn(ts, sigma_val)
            sc= score_net(x, ts.repeat(batch_size))
            if score_likelihood is not None:
                # 這裡可加一個隨時間衰減因子
                damp= torch.relu(1.- 2.*ts)  # 僅示例
                sc_lik= score_likelihood(x)
                sc= sc + sc_lik*damp
            drift= (g_val**2)* sc* dt
            x= x + drift + math.sqrt(dt)* g_val* torch.randn_like(x)
    return x

##############################################################################
#  Part B: 40維Lorenz96 + LPF (合併自第二段), 僅保留主要函數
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
    保持粒子多樣性的一種做法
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
    Gaspari-Cohn局地化函數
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
    構造Toeplitz形式的局地相關矩陣
    """
    from scipy.linalg import toeplitz
    rho0 = np.zeros(size)
    for j in range(size):
        rho0[j] = comp_cov_factor(j,localP)
    Loc = toeplitz(rho0, rho0)
    return Loc

def LPF(xbi, yo, R, ObsOp, LOC_MAT):
    """
    局地粒子濾波 (Dirac δ 粒子濾波)
    xbi: shape = (n, N) 表示 n=40 維度, N 粒子數
    yo: 觀測向量 (m,)
    R: 觀測協方差 (m,m)
    ObsOp: 觀測算子
    LOC_MAT: 局地化矩陣
    """
    n,N = xbi.shape
    m   = yo.shape[0]
    alpha = 0.99

    # 這裡先把局地化矩陣做一次“映射”，可根據需求定制
    LocM = ObsOp(LOC_MAT)

    xbio = xbi.copy()
    wo   = np.ones((n,N))
    w1   = np.zeros(N)

    hx  = ObsOp(xbi)
    hxo = ObsOp(xbio)

    for i in range(m):
        hxi = hx[i,:]
        hxoi= hxo[i,:]
        r   = R[i,i]
        loc = LocM[i,:]*alpha

        for k in range(N):
            d1 = (yo[i]-hxi[k])/np.sqrt(2*r)
            wn = np.exp(-d1*d1)/np.sqrt(2*np.pi)
            w1[k] = (wn-1)*alpha + 1

        for k in range(N):
            d2 = (yo[i]-hxoi[k])/np.sqrt(2*r)
            wn2= np.exp(-d2*d2)/np.sqrt(2*np.pi)
            wo[:,k] *= ((wn2-1)*loc + 1)

        w1sum = np.sum(w1)
        w1 /= w1sum

        wosum = np.sum(wo, axis=1)
        for j in range(n):
            wo[j,:] /= wosum[j]

        # 後驗均值方差
        xb = np.zeros(n)
        for k2 in range(N):
            xb += wo[:,k2]*xbio[:,k2]
        var_b = np.zeros(n)
        for k2 in range(N):
            var_b += wo[:,k2]*(xbio[:,k2]- xb)**2 * N/(N-1)

        idx = SIR(w1)
        idx = Indexswift(idx)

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
                + r1*(xbi_loc[:, idx[kk]] - xb_loc)
                + r2*( xbi_loc[:,kk] - xb_loc )
            )

        pfm  = np.zeros(n0)
        for kk in range(N):
            pfm += xai[row_mask, kk]/N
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
    Lorenz96, n=40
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
    k1 = rhs(state, *args)
    k2 = rhs(state + k1*dt/2, *args)
    k3 = rhs(state + k2*dt/2, *args)
    k4 = rhs(state + k3*dt,   *args)
    return state + (dt/6)*(k1 + 2*k2 + 2*k3 + k4)

##############################################################################
#  主程式：對比 Q-SPF 與 LPF，在 40維Lorenz96+隨機衝擊 上的表現
##############################################################################

# 觀測算子（此處直接採用“恆等映射”）
def h_operator(x):
    return x

if __name__ == "__main__":
    np.random.seed(123)
    torch.manual_seed(123)

    device = 'cpu'
    d = 40
    F_value = 8.0
    dt = 0.05
    T = 100

    # 構造真實軌跡 xTrue
    x0_true = F_value*np.ones(d)
    x0_true[19] += 0.1
    spinup_steps = 200
    for _ in range(spinup_steps):
        x0_true = RK4(Lorenz96, x0_true, dt, F_value)

    xTrue = np.zeros((T+1, d))
    xTrue[0,:] = x0_true.copy()
    for k in range(T):
        x_next = RK4(Lorenz96, xTrue[k,:], dt, F_value)
        xTrue[k+1,:] = x_next

    # 在指定時刻加“隨機衝擊”
    shock_scale = 5.0
    shock_times = [22, 42, 63]
    for st in shock_times:
        if st<=T:
            xTrue[st,:] += np.random.normal(0, shock_scale, size=(d,))

    # 構造觀測
    sigma_obs = 0.5
    Y_obs = xTrue + np.random.randn(T+1, d)*sigma_obs

    # LPF 參數
    N_particles = 10000
    R_mat = (sigma_obs**2)*np.eye(d)
    localP = 3
    LocMat = Rho(localP, d)

    # Q-SPF 參數
    q_val=1.4
    sigma_val=25.0
    K_sde = 800

    # 預先生成 Q-高斯樣本
    total_pre_sample = 200000
    build_q_gauss_offline(total_num=total_pre_sample, x_dim=d, q=q_val,
                          device='cpu', batch_partial=1000)

    # 初始化 ScoreNet
    score_prior= ScoreNet(x_dim=d, hidden_depth=2, embed_dim=200, use_bn=True).to(device)

    # LPF 初始粒子
    xai_lpf = np.zeros((d, N_particles))
    B0 = 1.0
    for i in range(N_particles):
        xai_lpf[:,i] = xTrue[0,:] + np.random.normal(0, B0, size=(d,))

    # Q-SPF 初始樣本 (用於初次訓練)
    sample_size_init= 2000
    x_init = []
    for _ in range(sample_size_init):
        x_init.append( xTrue[0,:] + np.random.normal(0, B0, size=(d,)) )
    x_init = torch.tensor(np.array(x_init), dtype=torch.float32, device=device)

    print("\n=== [1] 训练 ScoreNet (init) ===")
    train_qgauss(score_prior, x_init, q_val=q_val, sigma_val=sigma_val,
                 lr=1e-3, batch_size=500, n_epochs=50,
                 device=device, print_interval=10)

    Est_QSPF = np.zeros((T+1, d))
    Est_LPF  = np.zeros((T+1, d))
    Est_QSPF[0,:] = xTrue[0,:].copy()
    Est_LPF[0,:]  = xTrue[0,:].copy()

    # ========== 主循環 ========== 
    for k in range(T):
        print(f"\n=== Time step {k} -> {k+1} ===")
        obs_kplus1 = Y_obs[k+1,:]

        # (A) LPF
        for i in range(N_particles):
            x_fore = RK4(Lorenz96, xai_lpf[:,i], dt, F_value)
            xai_lpf[:,i] = x_fore
        xai_lpf = LPF(xai_lpf, obs_kplus1, R_mat, h_operator, LocMat)
        Est_LPF[k+1,:] = np.mean(xai_lpf, axis=1)

        # (B) Q-SPF
        def sc_lik_fn(xx):
            return my_likelihood_score(xx, obs_kplus1, sigma_obs=sigma_obs)

        batch_size_qspf = 3000
        x_post_samples = Euler_Maruyama_sampler_q(
            score_net= score_prior,
            diffusion_coeff_fn= diffusion_coeff,
            q_val= q_val, sigma_val= sigma_val,
            batch_size= batch_size_qspf, x_dim=d,
            num_steps= K_sde, device=device,
            score_likelihood= sc_lik_fn
        )
        x_post_mean = torch.mean(x_post_samples, dim=0).cpu().numpy()
        Est_QSPF[k+1,:] = x_post_mean

        # 前向積分一批樣本，為下個時刻再訓練做準備
        x_post_np = x_post_samples.cpu().numpy()
        x_prior_list = []
        for bidx in range(batch_size_qspf):
            x_fore = RK4(Lorenz96, x_post_np[bidx,:], dt, F_value)
            x_prior_list.append(x_fore)
        x_prior_batch = torch.tensor(np.array(x_prior_list), dtype=torch.float32, device=device)

        print(f"Re-train ScoreNet at step {k} ...")
        train_qgauss(score_prior, x_prior_batch, q_val=q_val, sigma_val=sigma_val,
                     lr=1e-4, batch_size=500, n_epochs=20,
                     device=device, print_interval=5)

    # ========== 與上一段代碼一致的繪圖設置 ========== 
    matplotlib.rcParams['font.family'] = 'Times New Roman'
    matplotlib.rcParams['font.size']   = 14

    # 選擇要畫的三個分量
    idx_list = [0, 19, 38]  # x1, x20, x39
    # 將時間 0--T 映射到 0--1
    tgrid = np.linspace(0, 1, T+1)
    # 衝擊時刻歸一化
    shock_positions = np.array(shock_times)/(T)

    plt.figure(figsize=(8,10), dpi=300)
    for i, idx in enumerate(idx_list):
        plt.subplot(len(idx_list),1,i+1)
        # 真值：黑色實線+正方形
        plt.plot(tgrid, xTrue[:, idx], color='k', marker='s',
                 linewidth=1.2, markersize=4, label='Real State')
        # LPF：熒光綠虛線+圓圈
        plt.plot(tgrid, Est_LPF[:, idx], color='lime', linestyle='--', marker='o',
                 linewidth=1.2, markersize=4, label='LPF Estimated State')
        # Q-SPF：正紅色點畫線+倒三角
        plt.plot(tgrid, Est_QSPF[:, idx], color='red', linestyle='-.', marker='v',
                 linewidth=1.2, markersize=4, label='q-SPF Estimated State')

        # 衝擊時刻的垂直虛線
        for sp in shock_positions:
            plt.axvline(x=sp, color='gray', linestyle=':', linewidth=1.0)

        # 自動設置縱軸範圍並每隔5顯示刻度
        minv = min(xTrue[:,idx].min(), Est_LPF[:,idx].min(), Est_QSPF[:,idx].min()) - 5
        maxv = max(xTrue[:,idx].max(), Est_LPF[:,idx].max(), Est_QSPF[:,idx].max()) + 5
        plt.ylim([minv, maxv])
        y_ticks_start = np.round(minv/5)*5
        y_ticks_end   = np.round(maxv/5+1)*5
        plt.yticks(np.arange(y_ticks_start, y_ticks_end, 5))

        if i == 0:
            plt.title("Comparison of LPF vs q-SPF vs True (h=x)", fontsize=16)
        plt.ylabel(f"x[{idx+1}]", fontsize=14)

        if i == len(idx_list)-1:
            plt.xlabel("Time", fontsize=14)

        plt.legend(fontsize=12, loc='best')

    plt.tight_layout()
    plt.show()

    # ========== 將模擬結果導出到 Excel 表格 ========== 
    # 這裡將 (T+1)個時刻的: 時間tgrid、真值xTrue、LPF估計Est_LPF、q-SPF估計Est_QSPF
    # 拼成一個 (T+1) x (1+3*d) 的表格並保存
    all_data = np.column_stack([
        tgrid,
        xTrue,     # shape=(T+1, d)
        Est_LPF,   # shape=(T+1, d)
        Est_QSPF   # shape=(T+1, d)
    ])
    col_names = ["Time"] \
                + [f"RealState_{i+1}" for i in range(d)] \
                + [f"LPF_{i+1}"       for i in range(d)] \
                + [f"QSPF_{i+1}"      for i in range(d)]

    df = pd.DataFrame(all_data, columns=col_names)
    df.to_excel("Lorenz96_QSPF_LPF_results.xlsx", index=False)
    print("Done! All estimates computed and saved to Excel.")
