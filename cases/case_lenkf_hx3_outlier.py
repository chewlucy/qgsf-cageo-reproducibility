#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Repository case file for the public Computers & Geosciences reproducibility package.

Original working source provided by the authors and preserved here with an English
filename for repository clarity. Comments in the body may remain bilingual.

Case key: case_lenkf_hx3_outlier
Output file(s): results_with_outliers.xlsx
"""

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.linalg import toeplitz

##############################################################################
# 1. Lorenz96 模型 & RK4 积分
##############################################################################
def Lorenz96(x, F):
    """
    40维 Lorenz96: dx_i/dt = (x[i+1] - x[i-2]) * x[i-1] - x[i] + F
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
# 2. 构造真值轨迹 + 随机冲击 + 观测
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

# 在若干时刻加随机冲击
shock_scale = 5.0
shock_times = [22, 42, 63]
for st in shock_times:
    if st <= N_steps:
        xTrue[st] += np.random.normal(0, shock_scale, size=n_dim)

##############################################################################
# 观测生成： y = (x^3) + 噪声
##############################################################################
sigma_obs = 0.01
Y_obs = (xTrue ** 3) + np.random.normal(0, sigma_obs, size=xTrue.shape)

# ========== 在此处注入观测异常值 (Outliers) ==========
outlier_fraction = 0.5  # 这里写了50%，可根据需求调整
num_outliers = int(outlier_fraction * (N_steps+1) * n_dim)
Y_obs_flat = Y_obs.flatten()

np.random.seed(2)
outlier_indices = np.random.choice(len(Y_obs_flat), size=num_outliers, replace=False)
large_noise_scale = 5
Y_obs_flat[outlier_indices] += np.random.normal(0, large_noise_scale * sigma_obs, size=num_outliers)

# 重新 reshape 回到与 Y_obs 相同的形状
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
# 4. LEnKF 核心 (非线性观测算子 H(x)=x^3)
##############################################################################
def LEnKF_nonlinear(x_ens, y_obs, R, loc_mat):
    """
    局地集合卡尔曼滤波, 观测算子 H(x) = x^3。

    参数：
      x_ens:  shape=(n_dim, N_ens)   当前时刻的“背景”集合 (预测集合)
      y_obs:  shape=(n_dim,)         实际观测（非线性真值: x^3 + 噪声）
      R:      shape=(n_dim, n_dim)   观测噪声协方差 (可含非对角相关)
      loc_mat:shape=(n_dim, n_dim)   Gaspari-Cohn 局地化矩阵

    返回：
      x_ens_a:  经过同化后的“分析”集合
    """
    n, N_ens = x_ens.shape

    # 1) 背景均值/扰动
    x_mean = np.mean(x_ens, axis=1)         # shape=(n,)
    X_pert = x_ens - x_mean[:, None]        # shape=(n, N_ens)

    # 2) 观测空间中的集合成员 y_ens = H(x_ens) = (x_ens)^3
    y_ens = x_ens ** 3                      # shape=(n, N_ens)
    y_mean = np.mean(y_ens, axis=1)         # shape=(n,)
    Y_pert = y_ens - y_mean[:, None]        # shape=(n, N_ens)

    # 3) 交叉协方差 B_xy、观测协方差 B_yy
    B_xy = (1/(N_ens-1)) * (X_pert @ Y_pert.T)   # shape=(n,n)
    B_yy = (1/(N_ens-1)) * (Y_pert @ Y_pert.T)   # shape=(n,n)

    # 4) 进行局地化 (逐元素乘)
    B_xy_loc = loc_mat * B_xy
    B_yy_loc = loc_mat * B_yy

    # 5) 构造 (H P H^T + R) 并加微量对角增强，做矩阵求逆
    epsilon = 1e-6
    HPHT = B_yy_loc + R + epsilon * np.eye(n)
    try:
        HPHT_inv = np.linalg.inv(HPHT)
    except np.linalg.LinAlgError:
        HPHT_inv = np.linalg.pinv(HPHT)

    # 6) 卡尔曼增益 K = B_xy_loc (B_yy_loc + R)^-1
    K = B_xy_loc @ HPHT_inv   # shape=(n,n)

    # 7) 分析集合更新 (Perturbed Observation)
    x_ens_a = np.zeros_like(x_ens)
    for i in range(N_ens):
        # 对观测加上随机扰动，保证方差一致
        y_i = y_obs + np.random.multivariate_normal(mean=np.zeros(n), cov=R)
        # 创新 (innovation)
        innov = y_i - y_ens[:, i]
        # 同化更新
        x_ens_a[:, i] = x_ens[:, i] + K @ innov

    return x_ens_a


##############################################################################
# 5. 主流程
##############################################################################
np.random.seed(42)

# 1) 集合大小 (Ensemble Size)
N_ens = 1000

# 2) 初始背景
B0_sigma = 2.0
x0_bg = xTrue[0] + np.random.normal(0, B0_sigma, size=n_dim)

# 3) 初始化集合
x_ens = np.zeros((n_dim, N_ens))
for i in range(N_ens):
    x_ens[:, i] = x0_bg + np.random.normal(0, B0_sigma, size=n_dim)

# -------------------------------------------------------------------------
# (1) 在协方差 R 中引入相关 (rho) 而不再是对角矩阵
# -------------------------------------------------------------------------
rho = 0.9
R_mat = sigma_obs**2 * (rho * np.ones((n_dim, n_dim)) + (1-rho)*np.eye(n_dim))

# Gaspari-Cohn 局地化矩阵
loc_radius = 8
loc_mat = build_local_matrix(loc_radius, n_dim)

# 储存 LEnKF 分析（估计）的时间序列
xEst_LEnKF = np.zeros((N_steps+1, n_dim))
xEst_LEnKF[0] = np.mean(x_ens, axis=1)

# -------------------------------------------------------------------------
# (2) 在主循环中加入乘性通胀因子 (inflation_factor)
# -------------------------------------------------------------------------
inflation_factor = 1.2

for k in range(N_steps):
    # ========== (A) 预测 ========== 
    for i in range(N_ens):
        x_for = RK4(Lorenz96, x_ens[:, i], dt, F_value)
        x_ens[:, i] = x_for

    # [通胀操作]: 对预测后的集合做乘性通胀
    x_for_mean = np.mean(x_ens, axis=1)           # 均值
    X_for_pert = x_ens - x_for_mean[:, None]      # 扰动
    X_for_pert_inflated = inflation_factor * X_for_pert
    x_ens = x_for_mean[:, None] + X_for_pert_inflated

    # ========== (B) 同化 ========== 
    x_ens = LEnKF_nonlinear(x_ens, Y_obs[k+1], R_mat, loc_mat)

    # 记录分析均值
    xEst_LEnKF[k+1] = np.mean(x_ens, axis=1)


##############################################################################
# 6. 绘图
##############################################################################
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['font.size']   = 14

idx_list = [0, 19, 38]
time_grid = np.arange(N_steps+1)*dt

plt.figure(figsize=(8,10), dpi=300)
for i, idx in enumerate(idx_list):
    plt.subplot(len(idx_list), 1, i+1)

    # 真值：黑色实线
    plt.plot(time_grid, xTrue[:, idx], color='k', marker='s', linewidth=1.2, markersize=4,
             label='Real State')

    # LEnKF：品红色
    plt.plot(time_grid, xEst_LEnKF[:, idx], color='magenta', linestyle='-.', marker='v',
             linewidth=1.2, markersize=4, label='LEnKF Estimated')

    # 冲击时刻画竖线
    for st in shock_times:
        plt.axvline(x=st*dt, color='gray', linestyle=':', linewidth=1.0)

    y_min = min(xTrue[:,idx].min(), xEst_LEnKF[:,idx].min()) - 5
    y_max = max(xTrue[:,idx].max(), xEst_LEnKF[:,idx].max()) + 5
    plt.ylim([y_min, y_max])

    if i == 0:
        plt.title("Comparison of LEnKF vs True (y = x^3) with Outliers")

    plt.ylabel(f"x[{idx+1}]")
    if i == len(idx_list)-1:
        plt.xlabel("Time")

    plt.legend(fontsize=12, loc='best')

plt.tight_layout()
plt.show()


##############################################################################
# 7. 将主要结果输出到 Excel
##############################################################################
df_xTrue = pd.DataFrame(xTrue)
df_Yobs = pd.DataFrame(Y_obs)
df_xEst_LEnKF = pd.DataFrame(xEst_LEnKF)

with pd.ExcelWriter("results_with_outliers.xlsx") as writer:
    df_xTrue.to_excel(writer, sheet_name="True_State", index=False)
    df_Yobs.to_excel(writer, sheet_name="Observations", index=False)
    df_xEst_LEnKF.to_excel(writer, sheet_name="LEnKF_Estimation", index=False)

print("程序运行结束，主要结果已保存到 'results_with_outliers.xlsx'。")
