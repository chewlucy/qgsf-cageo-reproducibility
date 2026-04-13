#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Repository case file for the public Computers & Geosciences reproducibility package.

Original working source provided by the authors and preserved here with an English
filename for repository clarity. Comments in the body may remain bilingual.

Case key: case_lenkf_hx_outlier
Output file(s): Lorenz96_LEnKF_Outlier.xlsx
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.linalg import toeplitz
import pandas as pd  # <<< 新增，用于输出到 Excel

##############################################################################
# 1. Lorenz96 模型 & RK4 积分
##############################################################################
def Lorenz96(x, F):
    """
    40维 Lorenz96: dx_i/dt = (x_{i+1} - x_{i-2}) * x_{i-1} - x_i + F
    使用循环索引 i±k 超过边界时 mod n
    """
    n = len(x)
    dx = np.zeros(n)
    for i in range(n):
        i_m2 = (i - 2) % n
        i_m1 = (i - 1) % n
        i_p1 = (i + 1) % n
        dx[i] = (x[i_p1] - x[i_m2]) * x[i_m1] - x[i] + F
    return dx

def RK4(rhs, x, dt, *args):
    k1 = rhs(x, *args)
    k2 = rhs(x + 0.5*dt*k1, *args)
    k3 = rhs(x + 0.5*dt*k2, *args)
    k4 = rhs(x + dt*k3,     *args)
    return x + (dt/6.)*(k1 + 2.*k2 + 2.*k3 + k4)


##############################################################################
# 2. 构造真值轨迹 + 随机冲击 + 观测 (含Outliers)
##############################################################################
n_dim = 40         # 状态维度
F_value = 8.0      # Lorenz96 常数项
dt = 0.01
T = 1.0
N_steps = int(T/dt)  # =100

# 初始真值
x0 = F_value * np.ones(n_dim)
x0[19] += 0.1  # 在第20维上加一点小扰动

# 真值轨迹
xTrue = np.zeros((N_steps+1, n_dim))
xTrue[0] = x0.copy()

# 积分得到真值
for k in range(N_steps):
    x_next = RK4(Lorenz96, xTrue[k], dt, F_value)
    xTrue[k+1] = x_next

# 在指定时刻 n=22,42,63 加随机冲击
shock_scale = 5.0  # 冲击强度
shock_times = [22, 42, 63]
for st in shock_times:
    if st <= N_steps:
        xTrue[st] += np.random.normal(0, shock_scale, size=n_dim)

# 观测：假设对所有 40 维都有观测，每个时刻都观测
sigma_obs = 0.5
Y_obs = xTrue + np.random.normal(0, sigma_obs, size=xTrue.shape)

# ========== 在此处注入观测异常值 (Outliers) ==========
outlier_fraction = 0.7  # 假设 50% 的观测为异常值（此处与注释相符）
num_outliers = int(outlier_fraction * (N_steps+1) * n_dim)
Y_obs_flat = Y_obs.flatten()

np.random.seed(2)
outlier_indices = np.random.choice(len(Y_obs_flat), size=num_outliers, replace=False)
large_noise_scale = 5
Y_obs_flat[outlier_indices] += np.random.normal(0, large_noise_scale * sigma_obs, size=num_outliers)
Y_obs = Y_obs_flat.reshape(N_steps+1, n_dim)
# ========== 注入异常值完成 ==========


##############################################################################
# 3. Gaspari-Cohn 局地化函数
##############################################################################
def comp_cov_factor(z, c):
    z = abs(z)
    if z <= c:
        r = z/c
        return (((-0.25*r + 0.5)*r + 0.625)*r - 5.0/3.0)*r**2 + 1.0
    elif z >= 2*c:
        return 0.0
    else:
        r = z/c
        return ((((r/12.0 - 0.5)*r + 0.625)*r + 5.0/3.0)*r - 5.0)*r + 4.0 - 2.0/(3.0*r)

def build_local_matrix(c, size):
    """
    构造Toeplitz形式的局地化矩阵 (Gaspari-Cohn)
    """
    base = np.zeros(size)
    for j in range(size):
        base[j] = comp_cov_factor(j, c)
    LocMat = toeplitz(base, base)
    return LocMat


##############################################################################
# 4. LEnKF 核心
##############################################################################
def LEnKF(x_ens, y_obs, R, loc_mat):
    """
    局地集合卡尔曼滤波(假设观测算子 H=I, 直接观测全部40维)。
      x_ens: (n_dim, N_ens)
      y_obs: (n_dim,) 观测
      R: (n_dim, n_dim) 观测噪声协方差
      loc_mat: (n_dim, n_dim) Gaspari-Cohn 局地化矩阵

    返回 x_ens_a: 经过同化后的分析集合
    """
    n, N_ens = x_ens.shape

    # 背景均值
    x_mean = np.mean(x_ens, axis=1)  # shape=(n,)

    # 背景扰动
    X_pert = x_ens - x_mean[:, None]  # shape=(n, N_ens)

    # 集合背景协方差 (n x n)
    B = (1/(N_ens-1)) * (X_pert @ X_pert.T)

    # 局地化
    B_loc = loc_mat * B

    # 协方差加微量对角增强，避免数值奇异
    epsilon = 1e-3
    HPHT = B_loc + R + epsilon*np.eye(n)

    try:
        HPHT_inv = np.linalg.inv(HPHT)
    except np.linalg.LinAlgError:
        HPHT_inv = np.linalg.pinv(HPHT)

    # 卡尔曼增益 K
    K = B_loc @ HPHT_inv   # (n,n)

    # 分析集合
    x_ens_a = np.zeros_like(x_ens)
    for i in range(N_ens):
        # 观测模拟 + 采样
        y_i = y_obs + np.random.multivariate_normal(mean=np.zeros(n), cov=R)
        # 创新
        innov = y_i - x_ens[:,i]
        # 同化更新
        x_ens_a[:,i] = x_ens[:,i] + K @ innov

    return x_ens_a

##############################################################################
# 5. 主流程：使用 LEnKF (N=1000) 进行过滤
##############################################################################
np.random.seed(42)  # 固定随机种子，便于复现
N_ens = 1000

# 初始背景 (均值)
B0_sigma = 1.0
x0_bg = xTrue[0] + np.random.normal(0, B0_sigma, size=n_dim)

# 初始化集合
x_ens = np.zeros((n_dim, N_ens))
for i in range(N_ens):
    x_ens[:, i] = x0_bg + np.random.normal(0, B0_sigma, size=n_dim)

# 观测噪声协方差 R
R_mat = (sigma_obs**2)*np.eye(n_dim)

# Gaspari-Cohn 局地化矩阵
loc_radius = 3
loc_mat = build_local_matrix(loc_radius, n_dim)

# 储存 LEnKF 分析（估计）的时间序列
xEst_LEnKF = np.zeros((N_steps+1, n_dim))
xEst_LEnKF[0] = np.mean(x_ens, axis=1)

for k in range(N_steps):
    # (A) 预测
    for i in range(N_ens):
        x_for = RK4(Lorenz96, x_ens[:, i], dt, F_value)
        x_ens[:, i] = x_for

    # (B) 同化
    x_ens = LEnKF(x_ens, Y_obs[k+1], R_mat, loc_mat)
    xEst_LEnKF[k+1] = np.mean(x_ens, axis=1)


##############################################################################
# 6. 绘图: 对比 x1, x20, x39 维度 (python下标 0,19,38)
##############################################################################
# 设置字体
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['font.size']   = 14

idx_list = [0, 19, 38]
time_grid = np.arange(N_steps+1)*dt

plt.figure(figsize=(8,10), dpi=300)
for i, idx in enumerate(idx_list):
    plt.subplot(len(idx_list), 1, i+1)

    # 真值：黑色实线，正方形标记 
    plt.plot(time_grid, xTrue[:, idx], color='k', marker='s', linewidth=1.2, markersize=4,
             label='Real State')

    # LEnKF：magenta 点划线，倒三角标记
    plt.plot(time_grid, xEst_LEnKF[:, idx], color='magenta', linestyle='-.', marker='v',
             linewidth=1.2, markersize=4, label='LEnKF Estimated State')

    # 冲击时刻画竖线
    for st in shock_times:
        plt.axvline(x=st*dt, color='gray', linestyle=':', linewidth=1.0)

    # 可根据数据范围上下留白
    y_min = min(xTrue[:,idx].min(), xEst_LEnKF[:,idx].min()) - 5
    y_max = max(xTrue[:,idx].max(), xEst_LEnKF[:,idx].max()) + 5
    plt.ylim([y_min, y_max])

    if i == 0:
        plt.title("LEnKF vs True (with outliers)")

    plt.ylabel(f"x[{idx+1}]")
    if i == len(idx_list)-1:
        plt.xlabel("Time")

    plt.legend(fontsize=12, loc='best')

plt.tight_layout()
plt.show()

##############################################################################
# 7. 将结果输出到 Excel
##############################################################################
# 构造数据列： [Time, xTrue各维, xEst_LEnKF各维]
all_data = np.column_stack([
    time_grid,
    xTrue,         # shape=(N_steps+1, n_dim)
    xEst_LEnKF     # shape=(N_steps+1, n_dim)
])
# 列名
col_names = (["Time"]
             + [f"True_{i+1}" for i in range(n_dim)]
             + [f"LEnKF_{i+1}" for i in range(n_dim)])

# 转为 DataFrame 并输出到 Excel
df = pd.DataFrame(all_data, columns=col_names)
excel_filename = "Lorenz96_LEnKF_Outlier.xlsx"
df.to_excel(excel_filename, index=False)
print(f"\n结果已写入 Excel 文件: {excel_filename}")
