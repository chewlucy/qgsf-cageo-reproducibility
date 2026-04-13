#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Repository case file for the public Computers & Geosciences reproducibility package.

Original working source provided by the authors and preserved here with an English
filename for repository clarity. Comments in the body may remain bilingual.

Case key: case_lenkf_hx3_clean
Output file(s): case-specific outputs
"""

import numpy as np 
import matplotlib
import matplotlib.pyplot as plt
from scipy.linalg import toeplitz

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
shock_times = [22, 42, 63]  # 只示例添加了3次
for st in shock_times:
    if st <= N_steps:
        xTrue[st] += np.random.normal(0, shock_scale, size=n_dim)

##############################################################################
# 观测生成：由  y = (x^3) + 噪声
##############################################################################
sigma_obs = 0.01

# ------------ 1) 非线性观测算子  ------------
# 注意：这里假设观测维度与状态维度相同，都为 40 维
# 如果你的实际问题中观测维度不同，需要额外处理。
Y_obs = (xTrue ** 3) + np.random.normal(0, sigma_obs, size=xTrue.shape)

# ========== 在此处注入观测异常值 (Outliers) ========== 
# 仅示例如何与原脚本兼容
outlier_fraction = 0  # 这里假设一半观测是异常值，仅演示
num_outliers = int(outlier_fraction * (N_steps+1) * n_dim)
Y_obs_flat = Y_obs.flatten()

np.random.seed(2)
outlier_indices = np.random.choice(len(Y_obs_flat), size=num_outliers, replace=False)
large_noise_scale = 5
# 对这些观测加入更大的噪声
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
# 4. LEnKF 核心 (非线性观测算子 H(x)=x^3)
##############################################################################
def LEnKF_nonlinear(x_ens, y_obs, R, loc_mat):
    """
    局地集合卡尔曼滤波，观测算子 H(x) = x^3。
    
    参数：
      x_ens:  shape=(n_dim, N_ens)   当前时刻的“背景”集合
      y_obs:  shape=(n_dim,)         实际观测（非线性真值: x^3 + 噪声）
      R:      shape=(n_dim, n_dim)   观测噪声协方差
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
    #    B_xy = E[(x - x_mean)(y - y_mean)^T]
    #    B_yy = E[(y - y_mean)(y - y_mean)^T]
    B_xy = (1/(N_ens-1)) * (X_pert @ Y_pert.T)   # shape=(n,n)
    B_yy = (1/(N_ens-1)) * (Y_pert @ Y_pert.T)   # shape=(n,n)

    # 4) 进行局地化
    #    通常做法：对 B_xy 和 B_yy 分别与 loc_mat 做元素乘
    B_xy_loc = loc_mat * B_xy
    B_yy_loc = loc_mat * B_yy

    # 5) 构造 (H P H^T + R) 并加微量对角增强，做矩阵求逆
    epsilon = 0
    HPHT = B_yy_loc + R + epsilon * np.eye(n)
    try:
        HPHT_inv = np.linalg.inv(HPHT)
    except np.linalg.LinAlgError:
        HPHT_inv = np.linalg.pinv(HPHT)

    # 6) 卡尔曼增益 K
    #    K = B_xy_loc (B_yy_loc + R)^-1
    K = B_xy_loc @ HPHT_inv   # shape=(n,n)

    # 7) 分析集合更新
    x_ens_a = np.zeros_like(x_ens)
    for i in range(N_ens):
        # 给观测加上随机扰动，使得协方差更新与理论一致
        y_i = y_obs + np.random.multivariate_normal(
                        mean=np.zeros(n), cov=R)
        # 创新 innovation = (实际观测 - 该集合成员的观测预测)
        innov = y_i - y_ens[:, i]
        # 分析更新
        x_ens_a[:, i] = x_ens[:, i] + K @ innov

    return x_ens_a


##############################################################################
# 5. 主流程：使用 LEnKF (N=1000) 进行过滤
##############################################################################
np.random.seed(42)  # 固定随机种子，便于复现
N_ens = 1000

# 初始背景 (均值)
B0_sigma = 2.0
x0_bg = xTrue[0] + np.random.normal(0, B0_sigma, size=n_dim)

# 初始化集合
x_ens = np.zeros((n_dim, N_ens))
for i in range(N_ens):
    x_ens[:, i] = x0_bg + np.random.normal(0, B0_sigma, size=n_dim)

# 观测噪声协方差 R
R_mat = (sigma_obs**2)*np.eye(n_dim)

# Gaspari-Cohn 局地化矩阵
loc_radius = 8
loc_mat = build_local_matrix(loc_radius, n_dim)

# 储存 LEnKF 分析（估计）的时间序列
xEst_LEnKF = np.zeros((N_steps+1, n_dim))
xEst_LEnKF[0] = np.mean(x_ens, axis=1)

for k in range(N_steps):
    # (A) 预测：对每个集合成员做一步 Lorenz96 + RK4 积分
    for i in range(N_ens):
        x_for = RK4(Lorenz96, x_ens[:, i], dt, F_value)
        x_ens[:, i] = x_for

    # (B) 同化：注意这里调用的是“非线性观测”版本
    x_ens = LEnKF_nonlinear(x_ens, Y_obs[k+1], R_mat, loc_mat)

    # 分析均值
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

    # LEnKF：荧光正红色(这里用 magenta 代替)点划线，倒三角标记
    plt.plot(time_grid, xEst_LEnKF[:, idx], color='magenta', linestyle='-.', marker='v',
             linewidth=1.2, markersize=4, label='LEnKF Estimated')

    # 冲击时刻画竖线
    for st in shock_times:
        plt.axvline(x=st*dt, color='gray', linestyle=':', linewidth=1.0)

    # 根据数据范围自动调整Y轴，适度上下留白
    y_min = min(xTrue[:,idx].min(), xEst_LEnKF[:,idx].min()) - 5
    y_max = max(xTrue[:,idx].max(), xEst_LEnKF[:,idx].max()) + 5
    plt.ylim([y_min, y_max])

    if i == 0:
        plt.title("LEnKF vs True (y = x^3)")

    plt.ylabel(f"x[{idx+1}]")
    if i == len(idx_list)-1:
        plt.xlabel("Time")

    plt.legend(fontsize=12, loc='best')

plt.tight_layout()
plt.show()
