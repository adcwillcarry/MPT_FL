# -*- coding: utf-8 -*-
"""
MPT_FL_test.py

单张图像的 MPT-count 调试脚本（重构版 + 黑边 padding + 在 DT 上做“荧光增强”的创新）

核心算法模块（按顺序）：
  1) 阈值 + 初始 mask
  2) mask 修复（去小碎片 / 填洞 / closing）
  3) 几何距离变换 DT + 全局/局部 median 半径 + 荧光强度融合
       -> 得到“增强版 DT_raw”（结合了几何 + 荧光）
  4) 只在 DT 之后做一次平滑：
       · dt_blur = 高斯平滑(DT_raw, sigma = r_med / smooth_fac)
       · 在前景内把 dt_blur 归一化
       · dt_blur 同时作为“联合得分图 / 创新 DT”
  5) 在 dt_blur（联合得分图）上找局部极大值（同时要求几何 DT 足够大）
  6) 每个连通区域内部：
       · 用区域面积 / (局部典型细胞面积) 估计预计细胞数
       · 按 dt_blur 得分从大到小 + 近距 NMS 选出有限个候选（蓝点）
  7) 可选：在“几何 DT”上 hill-climb 到真正峰顶 + 半径过滤（红点）
  8) 可视化 & 导出中心点 CSV
"""

from __future__ import annotations

import os
import glob
import csv
from dataclasses import dataclass, field
from typing import Tuple, Dict, List, Optional

import numpy as np
import cv2


# =============================================================================
# 0) 数据结构定义（一般不用改）
# =============================================================================

@dataclass
class PathsConfig:
    """
    路径相关：
      image_dir        批量图像目录（single_image_path 为 None 时，从这里取第一张）
      out_dir          输出目录（所有 step 图像和 csv 都放这里）
      single_image_path 若不为 None，则只处理这一张图像
      pad_border       在原图四周加多少像素的黑边（避免边缘 cell 被截断）
    """
    image_dir: str = "./images"
    out_dir: str = "./out_MPT_FL"
    single_image_path: Optional[str] = None
    pad_border: int = 40


@dataclass
class ThresholdConfig:
    """
    阈值相关设置（min-peak 方法）：
      use_minpeak_thresh  True 用直方图 min-peak 阈值；False 用 fixed_thresh
      fixed_thresh        手动阈值（0~255），只有上面是 False 时才生效
      valley_pct          直方图 valley fallback：累积分布到多少百分位附近找谷底
      smooth_hist_sigma   直方图平滑的高斯 sigma（单位：灰度级）
      peak_prominence     第二个峰最低相对频率（占总像素的比例）
      min_peak_sep        第一个峰和第二个峰至少相隔多少灰度级
    """
    use_minpeak_thresh: bool = True
    fixed_thresh: int = 0
    valley_pct: float = 70.0
    smooth_hist_sigma: float = 2.0
    peak_prominence: float = 0.005
    min_peak_sep: int = 12


@dataclass
class DTConfig:
    """
    DT（距离变换）+ 几何规则：

      smooth_fac        创新 DT 的平滑尺度：sigma_dt = r_med / smooth_fac
      use_dt_smooth     True 时，对“增强版 DT_raw”做高斯平滑得到 dt_blur
      gamma             对几何 DT 做幂次增强：dt_geom <- dt_geom^gamma（>1 强化高值）
      rmin_fac_hp       全局半径过滤下限：r >= rmin_fac_hp * r_med 才保留
      tau_r             候选峰的最小半径比例：
                        需要几何 DT 满足 dt_geom > tau_r * r_med 才认为离边缘够远
      win_div           寻找局部极大值时的窗口尺寸：win ~= 2 * r_med / win_div
      cell_area_factor  区域面积 / (factor * π r_med_lab^2) 估计该区域中细胞数
      intra_nms_kclose  区域内部 NMS 的“接近距离系数”，
                        d <= kclose * min(r_i, r_j) 即认为两峰太近，只保留高分那个
      use_hill_climb    是否在“几何 DT”上做 hill-climb：
                        - True  : 蓝点再爬到 DT_geom 峰顶得到红点
                        - False : 最终红点 = 蓝点（不再移动）
    """
    smooth_fac: float = 3.0
    use_dt_smooth: bool = True
    gamma: float = 1.0
    rmin_fac_hp: float = 0.60
    tau_r: float = 0.62
    win_div: float = 2.0
    cell_area_factor: float = 3.0
    intra_nms_kclose: float = 1.0
    use_hill_climb: bool = False


@dataclass
class JointScoreConfig:
    """
    在“距离变换”上引入荧光的创新参数：

      - alpha_dt  : 几何 DT 权重，>1 更强调“离边缘远”的区域
      - alpha_int : 荧光权重；
                    =0  时完全忽略荧光（只看几何 DT）
                    >0 时，在前景内把原始荧光归一化后乘进去，得到“增强版 DT_raw”
    """
    alpha_dt: float = 1.3
    alpha_int: float = 0.2 #原0.2


@dataclass
class VizConfig:
    """
    可视化设置：
      mask_color   前景 mask 叠加到原图上的颜色（BGR）
      mask_alpha   叠加透明度（0 完全不加，1 完全变成纯色）
      save_debug   是否保存所有 step 调试图像
    """
    mask_color: Tuple[int, int, int] = (0, 255, 0)
    mask_alpha: float = 0.10
    save_debug: bool = True


@dataclass
class MPTConfig:
    """总配置，把上面所有子配置打包在一起"""
    paths: PathsConfig = field(default_factory=PathsConfig)
    thr: ThresholdConfig = field(default_factory=ThresholdConfig)
    dt: DTConfig = field(default_factory=DTConfig)
    joint: JointScoreConfig = field(default_factory=JointScoreConfig)
    viz: VizConfig = field(default_factory=VizConfig)


@dataclass
class MPTResult:
    """
    核心算法的输出 + 中间结果（用于画调试图）：
      centers        最终中心点 (N, 2) -> (y, x)
      radii          对应半径 (N,)
      mask_raw       简单阈值得到的原始 mask
      mask_refined   修复后的 mask
      dt_geom        几何 DT（基于修复后 mask 计算）
      dt_blur        创新 DT（几何 DT + 荧光增强 + 平滑 + 归一化）
      score          与 dt_blur 相同（联合得分图）
      ys0, xs0       所有候选峰的位置（step7）
      selected_idx   经过区域面积约束 + NMS 后保留下来的候选索引（step8）
      r_med          全局 median 半径（基于 dt_geom）
      T              最终使用的阈值
    """
    centers: np.ndarray
    radii: np.ndarray
    mask_raw: np.ndarray
    mask_refined: np.ndarray
    dt: np.ndarray          # 几何 DT
    dt_blur: np.ndarray     # 创新 DT （DT+荧光+平滑）
    score: np.ndarray       # = dt_blur
    ys0: np.ndarray
    xs0: np.ndarray
    selected_idx: np.ndarray
    r_med: float
    T: int


# =============================================================================
# 1) 用户配置区：所有参数只在这里调
# =============================================================================

USER_CFG = MPTConfig(
    paths=PathsConfig(
        image_dir="./images",          # 默认图像目录
        out_dir="./out_MPT_FL",        # 输出目录
        single_image_path=None,        # 想指定某张图就写路径；否则自动选 image_dir 第 1 张
        pad_border=40,                 # 四周黑边像素（一般略大于典型细胞半径）
    ),
    thr=ThresholdConfig(
        use_minpeak_thresh=True,       # True 用 min-peak 自动阈值
        fixed_thresh=0,                # 手动阈值（只在上面为 False 时用）
        valley_pct=70.0,
        smooth_hist_sigma=2.0,
        peak_prominence=0.005,
        min_peak_sep=12,
    ),
    dt=DTConfig(
        smooth_fac=3.0,                # 创新 DT 平滑尺度：越大越“原始”，越小越“模糊”
        use_dt_smooth=True,            # 是否对“增强 DT_raw”做高斯平滑
        gamma=1.0,                     # 对几何 DT 的幂次增强
        rmin_fac_hp=0.60,              # 全局半径过滤下限比例
        tau_r=0.62,                    # 候选峰几何 DT 的最小比例
        win_div=2.0,                   # 局部极大值窗口大小控制
        cell_area_factor=3.0,          # 区域面积 / (factor * π r_med_lab^2) -> 预估细胞数
        intra_nms_kclose=1.0,          # 区域内部近距 NMS 距离系数
        use_hill_climb=False,          # 先关掉 hill-climb：红点 ≈ 蓝点
    ),
    joint=JointScoreConfig(
        alpha_dt=1,                  # 几何 DT 权重
        alpha_int=0.4,                 # 荧光权重；设 0 就只用几何 DT
    ),
    viz=VizConfig(
        mask_color=(0, 255, 0),        # mask 叠加颜色（绿色）
        mask_alpha=0.10,               # mask 透明度
        save_debug=True,               # 是否保存所有 step 图像
    ),
)


# =============================================================================
# 2) 基础 I/O 与阈值计算
# =============================================================================

def read_gray_u8(path: str) -> np.ndarray:
    """读取任意图像为 8-bit 灰度"""
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if img.dtype == np.uint16:
        # 16bit -> 8bit
        img8 = (img / 256).astype(np.uint8)
    elif img.dtype == np.uint8:
        img8 = img
    else:
        # 其它类型（float 等）做线性归一化
        img8 = cv2.normalize(img, None, 0, 255,
                             cv2.NORM_MINMAX).astype(np.uint8)
    return img8


def gaussian1d_kernel(ksize: int, sigma: float) -> np.ndarray:
    """生成一维高斯核，用于直方图平滑"""
    x = np.arange(ksize) - (ksize - 1) / 2.0
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum() + 1e-12
    return k.astype(np.float32)


def _valley_fallback(hs: np.ndarray, thr_cfg: ThresholdConfig) -> int:
    """
    当无法可靠找到“两峰一谷”结构时的备用阈值：
      - 用直方图 CDF 的 valley_pct 位置附近找一个局部最小点
    """
    cdf = np.cumsum(hs)
    cdf /= (cdf[-1] + 1e-12)
    p = np.clip(thr_cfg.valley_pct / 100.0, 0.0, 1.0)
    T0 = int(np.searchsorted(cdf, p))
    T0 = max(1, min(254, T0))
    lo, hi = max(1, T0 - 6), min(254, T0 + 6)
    T = lo + int(np.argmin(hs[lo:hi+1]))
    return int(np.clip(T, 0, 255))


def minpeakthresh(img_u8: np.ndarray, thr_cfg: ThresholdConfig) -> int:
    """
    基于灰度直方图的 min-peak 阈值：
      - 找到第一个主要峰 p0（背景）
      - 在 p0 右侧找到一个满足 prominence 条件的第二峰 p1（前景）
      - 在两峰之间的 valley 处取最小值作为阈值
      - 如失败，则回退到 _valley_fallback
    """
    hist = cv2.calcHist([img_u8], [0], None, [256], [0, 256]) \
               .ravel().astype(np.float64)
    N = hist.sum() + 1e-12

    ksize = int(max(5, round(6 * thr_cfg.smooth_hist_sigma))) | 1
    k = gaussian1d_kernel(ksize, thr_cfg.smooth_hist_sigma)
    hs = np.convolve(hist, k, mode="same")

    # 找所有局部峰
    peaks = []
    for g in range(1, 255):
        if hs[g] >= hs[g-1] and hs[g] >= hs[g+1]:
            peaks.append(g)
    if not peaks:
        return _valley_fallback(hs, thr_cfg)

    # 第一个峰：全局最大
    p0 = int(np.argmax(hs))

    # 第二峰候选：在右边、足够远、频率够高
    cand = [p for p in peaks
            if p >= p0 + thr_cfg.min_peak_sep
            and (hs[p] / N) >= thr_cfg.peak_prominence]
    if len(cand) == 0:
        return _valley_fallback(hs, thr_cfg)

    # 选一个既高又离 p0 远的第二峰
    scores = [(hs[p] * (p - p0), p) for p in cand]
    scores.sort(reverse=True)
    p1 = int(scores[0][1])

    lo, hi = min(p0, p1), max(p0, p1)
    if hi - lo < 4:
        return _valley_fallback(hs, thr_cfg)

    # 两峰之间找 valley
    T = lo + int(np.argmin(hs[lo:hi+1]))
    if T <= 0 or T >= 255:
        return _valley_fallback(hs, thr_cfg)
    return int(T)


def get_threshold(img_u8: np.ndarray, thr_cfg: ThresholdConfig) -> int:
    """根据配置选择 min-peak 或固定阈值"""
    if not thr_cfg.use_minpeak_thresh:
        return int(thr_cfg.fixed_thresh)
    return int(minpeakthresh(img_u8, thr_cfg))


def mask_from_thresh(img_u8: np.ndarray, T: int) -> np.ndarray:
    """根据阈值生成二值 mask（0/1）"""
    return (img_u8.astype(np.int32) >= int(T)).astype(np.uint8)


def dt_and_median_radius(mask01: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    对二值 mask 计算“几何距离变换”：
      dt_geom[y,x] = 该前景点到最近背景的欧式距离（像素）
    返回：
      dt_geom : float32
      r_med   : 所有 dt_geom>0 的中位数，作为典型半径尺度
    """
    dt = cv2.distanceTransform(mask01, cv2.DIST_L2, 5).astype(np.float32)
    pos = dt[dt > 0]
    r_med = float(np.median(pos)) if pos.size else 8.0
    return dt, r_med


# =============================================================================
# 3) mask 修复：去碎片 / 填洞 / closing
# =============================================================================

def refine_mask(mask01: np.ndarray, r_med: float) -> np.ndarray:
    """
    对简单阈值得到的 mask 做三步修复：
      1) 去掉小面积碎片（面积 < 0.1 * π r_med^2）
      2) 填洞（保留背景区域，把“内部空洞”填回前景）
      3) 轻微 closing（平滑边界，连接小缺口）
    """
    mask8 = (mask01 > 0).astype(np.uint8) * 255
    h, w = mask8.shape

    # 1) 去小碎片
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask8, connectivity=8
    )
    typical_area = np.pi * (r_med ** 2)
    min_area = max(16, int(0.10 * typical_area))

    mask_clean = np.zeros_like(mask8)
    for lab in range(1, num_labels):
        area = stats[lab, cv2.CC_STAT_AREA]
        if area >= min_area:
            mask_clean[labels == lab] = 255

    # 2) 填洞：在反相图上做 flood fill，然后反过来得到“洞”
    inv = cv2.bitwise_not(mask_clean)
    ff = inv.copy()
    ff_mask = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, ff_mask, (0, 0), 255)
    holes = cv2.bitwise_not(ff)
    holes = cv2.bitwise_and(holes, cv2.bitwise_not(mask_clean))
    mask_filled = cv2.bitwise_or(mask_clean, holes)

    # 3) 轻微 closing
    rad = max(1, int(round(0.25 * r_med)))
    ksize = rad * 2 + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    mask_closed = cv2.morphologyEx(mask_filled, cv2.MORPH_CLOSE, kernel)

    mask_refined = (mask_closed > 0).astype(np.uint8)
    return mask_refined


# =============================================================================
# 4) 在 DT 上做“荧光增强”的创新 + 局部极大值
# =============================================================================

def _hill_climb_dt(dt_geom: np.ndarray, y: int, x: int,
                   max_iter: int = 25) -> Tuple[int, int]:
    """
    在“几何 DT”图上做一个简单的 hill-climb：
      - 从 (y,x) 出发，在 3×3 邻域中反复往 DT_geom 最大的方向走
      - 直到收敛到一个局部极大值为止
    最终返回峰顶的坐标 (y_peak, x_peak)
    """
    H, W = dt_geom.shape
    cy, cx = float(y), float(x)
    for _ in range(max_iter):
        y0, x0 = int(round(cy)), int(round(cx))
        y0 = max(1, min(H - 2, y0))
        x0 = max(1, min(W - 2, x0))
        w = dt_geom[y0 - 1:y0 + 2, x0 - 1:x0 + 2]
        iy, ix = np.unravel_index(np.argmax(w), (3, 3))
        ny, nx = y0 + (iy - 1), x0 + (ix - 1)
        if ny == y0 and nx == x0:
            break
        cy, cx = float(ny), float(nx)
    return int(round(cy)), int(round(cx))


def compute_enhanced_dt(dt_geom: np.ndarray,
                        img_u8: np.ndarray,
                        mask_ref: np.ndarray,
                        joint_cfg: JointScoreConfig) -> np.ndarray:
    """
    在“几何 DT”上引入荧光，构造“增强版 DT_raw”：

      1) 在前景内对 dt_geom 做归一化：
           D_norm = dt_geom / max(dt_geom)
      2) 若 alpha_int > 0：
           · 在前景内对原始荧光 img_u8 做归一化：I_norm
           · D_enh_raw = D_norm^alpha_dt * I_norm^alpha_int
         否则（alpha_int == 0）：
           · D_enh_raw = D_norm^alpha_dt

      返回：
         D_enh_raw : float32, 仅在前景内非零
    """
    m = (mask_ref > 0)
    H, W = dt_geom.shape
    D = dt_geom.astype(np.float32)

    D_enh_raw = np.zeros((H, W), dtype=np.float32)
    if not m.any():
        return D_enh_raw

    # 1) 归一化几何 DT
    D_norm = np.zeros_like(D, dtype=np.float32)
    valsD = D[m]
    dmax = float(valsD.max())
    if dmax > 0:
        D_norm[m] = valsD / (dmax + 1e-6)

    # 2) 决定是否引入荧光
    if joint_cfg.alpha_int > 0.0:
        I = img_u8.astype(np.float32)
        I_norm = np.zeros_like(I, dtype=np.float32)
        valsI = I[m]
        vmin = float(valsI.min())
        vmax = float(valsI.max())
        if vmax > vmin:
            I_norm[m] = (valsI - vmin) / (vmax - vmin + 1e-6)

        D_enh_raw[m] = (D_norm[m] ** joint_cfg.alpha_dt) * \
                       (I_norm[m] ** joint_cfg.alpha_int)
    else:
        # 只用几何 DT
        D_enh_raw[m] = (D_norm[m] ** joint_cfg.alpha_dt)

    D_enh_raw[~m] = 0.0
    return D_enh_raw


def _joint_local_maxima(score: np.ndarray,
                        dt_geom: np.ndarray,
                        mask01: np.ndarray,
                        r_med: float,
                        dt_cfg: DTConfig):
    """
    在“创新 DT / 联合得分图” score 上寻找局部极大值（候选中心）：

      条件：
        - score 在一个椭圆结构元素窗口内是最大值
        - 且几何 DT 满足 dt_geom > tau_r * r_med （离边缘足够远）
        - 且 mask01 为前景
    """
    H, W = score.shape
    win = max(3, int(round(2.0 * r_med / max(dt_cfg.win_div, 1e-6)))) | 1
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (win, win))
    mx = cv2.dilate(score, se)

    peaks = (score == mx) & (dt_geom > float(dt_cfg.tau_r) * r_med) & (mask01 > 0)
    ys, xs = np.where(peaks)
    return ys, xs


# =============================================================================
# 5) 核心检测：阈值 → mask → 几何 DT → 创新 DT → 区域内选峰 → hill-climb
# =============================================================================

def run_mpt_detector(img_u8: np.ndarray, cfg: MPTConfig) -> MPTResult:
    """
    对一张 8-bit 灰度图执行完整的 MPT 检测流程。
    返回 MPTResult，其中包含最终中心点、半径以及各中间结果。
    """
    thr_cfg = cfg.thr
    dt_cfg = cfg.dt
    joint_cfg = cfg.joint

    # ---- 1) 阈值 + 原始 mask ----
    T = get_threshold(img_u8, thr_cfg)
    mask_raw = mask_from_thresh(img_u8, T)

    # 用原始 mask 粗估一个尺度
    dt0, r_med0 = dt_and_median_radius(mask_raw)

    # ---- 2) mask 修复 ----
    mask_ref = refine_mask(mask_raw, r_med0)

    # ---- 3) 用修复后 mask 重新计算几何 DT + 全局 r_med ----
    dt_geom, r_med = dt_and_median_radius(mask_ref)

    # 可选：对几何 DT 做 gamma 增强
    if dt_cfg.gamma != 1.0:
        dt_geom = dt_geom ** dt_cfg.gamma
        pos = dt_geom[dt_geom > 0]
        r_med = float(np.median(pos)) if pos.size else r_med

    # 在几何 DT 上引入荧光，得到“增强版 DT_raw”
    dt_enh_raw = compute_enhanced_dt(dt_geom, img_u8, mask_ref, joint_cfg)

    # ---- 4) 只在这里做一次平滑，得到“创新 DT / 联合得分图” dt_blur ----
    if dt_cfg.use_dt_smooth:
        sigma = max(1.0, r_med / max(dt_cfg.smooth_fac, 1e-6))
        dt_blur = cv2.GaussianBlur(dt_enh_raw, (0, 0), sigma)
    else:
        dt_blur = dt_enh_raw.copy()

    # 在前景内归一化 dt_blur，得到最终用于排序的 score
    m = (mask_ref > 0)
    score = np.zeros_like(dt_blur, dtype=np.float32)
    if m.any():
        valsS = dt_blur[m]
        smax = float(valsS.max())
        if smax > 0:
            score[m] = valsS / (smax + 1e-6)
    score[~m] = 0.0

    # ---- 5) 在“创新 DT / 联合得分图”上找局部极大值（候选峰） ----
    ys0, xs0 = _joint_local_maxima(score, dt_geom, mask_ref,
                                   r_med=r_med, dt_cfg=dt_cfg)
    vals = score[ys0, xs0]  # 每个候选峰的得分（来自 dt_blur 归一化后）

    # ---- 6) 按连通区域进行“峰数控制” + 区域内部近距 NMS ----

    # 先对修复 mask 做连通域分割
    mask8 = (mask_ref > 0).astype(np.uint8) * 255
    num_labels, labels_cc, stats_cc, _ = cv2.connectedComponentsWithStats(
        mask8, connectivity=8
    )

    n_cand = len(ys0)
    # 记录每个连通区域里有哪些候选峰
    comp_indices: Dict[int, List[int]] = {}
    for idx in range(n_cand):
        lab = int(labels_cc[ys0[idx], xs0[idx]])
        if lab <= 0:
            continue
        comp_indices.setdefault(lab, []).append(idx)

    selected_idx_list: List[int] = []

    # 对每个连通区域单独处理
    for lab, idx_list in comp_indices.items():
        # 区域面积
        area = float(stats_cc[lab, cv2.CC_STAT_AREA])

        # 区域内部的几何 DT 中位数，作为局部典型半径
        comp_mask = (labels_cc == lab) & (dt_geom > 0)
        dt_lab = dt_geom[comp_mask]
        if dt_lab.size == 0:
            continue
        r_med_lab = float(np.median(dt_lab))

        # 区域面积 / (factor * π r_med_lab^2) 估计这一块中有多少细胞
        typical_area_lab = np.pi * (r_med_lab ** 2)
        target_area_lab = max(1.0, dt_cfg.cell_area_factor * typical_area_lab)
        n_expected = int(round(area / target_area_lab))
        if n_expected < 1:
            n_expected = 1

        # 候选峰按“创新 DT 得分”从大到小排序
        idx_sorted = sorted(idx_list, key=lambda k: vals[k], reverse=True)

        # 在该区域内做“近距 NMS”
        chosen: List[int] = []
        for k in idx_sorted:
            yk = int(ys0[k])
            xk = int(xs0[k])
            rk = float(dt_geom[yk, xk])  # 几何半径

            too_close = False
            for j in chosen:
                # 已选峰 j 的位置与半径
                yj = int(ys0[j])
                xj = int(xs0[j])
                rj = float(dt_geom[yj, xj])

                # 两峰之间的欧式距离
                dy = float(yk) - float(yj)
                dx = float(xk) - float(xj)
                d2 = dy * dy + dx * dx
                r_min = min(rk, rj)
                thr2 = (dt_cfg.intra_nms_kclose * r_min) ** 2

                if d2 <= thr2:
                    # 太近，认为属于同一细胞，只保留高分那个
                    too_close = True
                    break

            if too_close:
                continue

            chosen.append(k)
            if len(chosen) >= n_expected:
                # 该区域已经选满预期细胞数
                break

        selected_idx_list.extend(chosen)

    selected_idx = np.array(selected_idx_list, dtype=np.int32)

    # ---- 7) 可选：在“几何 DT”上 hill-climb 到峰顶 + 半径过滤 ----
    centers_list: List[Tuple[int, int]] = []
    radii_list: List[float] = []
    for idx in selected_idx:
        y = int(ys0[idx])
        x = int(xs0[idx])

        if dt_cfg.use_hill_climb:
            # 在几何 DT 上爬坡到局部最大（红点可能和蓝点略有偏移）
            y2, x2 = _hill_climb_dt(dt_geom, y, x)
        else:
            # 不爬坡：红点 = 蓝点
            y2, x2 = y, x

        r2 = float(dt_geom[y2, x2])
        # 全局半径过滤：太小的忽略
        if r2 < dt_cfg.rmin_fac_hp * r_med:
            continue
        centers_list.append((y2, x2))
        radii_list.append(r2)

    centers = np.array(centers_list, dtype=np.int32)
    radii = np.array(radii_list, dtype=np.float32)

    return MPTResult(
        centers=centers,
        radii=radii,
        mask_raw=mask_raw,
        mask_refined=mask_ref,
        dt=dt_geom,
        dt_blur=dt_blur,
        score=score,
        ys0=ys0,
        xs0=xs0,
        selected_idx=selected_idx,
        r_med=r_med,
        T=int(T),
    )


# =============================================================================
# 6) 可视化 / 导出
# =============================================================================

def apply_mask_overlay(img_u8: np.ndarray,
                       mask01: np.ndarray,
                       viz_cfg: VizConfig) -> np.ndarray:
    """
    把二值 mask 以半透明颜色叠加到灰度图上：
      - img_u8 : 灰度图（这里是已经 padding 之后的）
      - mask01 : 0/1 二值 mask
    """
    vis = cv2.cvtColor(img_u8, cv2.COLOR_GRAY2BGR)
    if mask01 is None:
        return vis
    mask = mask01.astype(bool)
    if not mask.any():
        return vis

    overlay_color = np.zeros_like(vis, dtype=np.uint8)
    overlay_color[:] = viz_cfg.mask_color

    vis_f = vis.astype(np.float32)
    overlay_f = overlay_color.astype(np.float32)
    vis_f[mask] = (1.0 - viz_cfg.mask_alpha) * vis_f[mask] + \
                  viz_cfg.mask_alpha * overlay_f[mask]
    return vis_f.astype(np.uint8)


def save_centers_csv(path: str,
                     centers: np.ndarray,
                     radii: np.ndarray) -> None:
    """把中心点 (y,x) 和半径写入 CSV"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["y", "x", "radius"])
        for (y, x), r in zip(centers, radii):
            w.writerow([int(y), int(x), float(r)])


def save_debug_images(img_u8: np.ndarray,
                      res: MPTResult,
                      stem: str,
                      out_dir: str,
                      viz_cfg: VizConfig) -> None:
    """
    调试可视化（和“在 DT 上做创新”的流程一一对应）：

      step1  : raw_padded                    原始灰度图（含黑边）
      step2a : mask_raw_binary               阈值得到的 mask（二值）
      step2b : mask_raw_overlay              mask_raw 叠加在原图上
      step3a : mask_refined_binary           修复后的 mask（二值）
      step3b : mask_refined_overlay          修复后的 mask 叠加原图
      step4  : enhanced_dt_blur_gray         创新 DT（几何 DT + 荧光增强 + 平滑 + 归一化）
      step5  : dt_geom_gray                  几何 DT（只看几何半径，用于解释 r_med、radius）
      step6  : enhanced_dt_all_candidates    创新 DT + 所有候选峰（黄点）
      step7  : enhanced_dt_region_nms        创新 DT + NMS 后候选（蓝点）
      step8  : final_centers_overlay         修复 mask + 最终中心点（红点）
      step9  : final_circles_overlay         修复 mask + 最终圆圈（绿圈+红点）
    """
    if not viz_cfg.save_debug:
        return

    os.makedirs(out_dir, exist_ok=True)

    # step1: 原图（已经 padding）
    cv2.imwrite(os.path.join(out_dir,
                             f"{stem}_step1_raw_padded.png"),
                img_u8)

    # step2: 原始 mask
    mask_raw_bin = (res.mask_raw * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir,
                             f"{stem}_step2a_mask_raw_binary.png"),
                mask_raw_bin)

    vis_mask_raw = apply_mask_overlay(img_u8, res.mask_raw, viz_cfg)
    cv2.imwrite(os.path.join(out_dir,
                             f"{stem}_step2b_mask_raw_overlay.png"),
                vis_mask_raw)

    # step3: 修复后的 mask
    mask_ref_bin = (res.mask_refined * 255).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir,
                             f"{stem}_step3a_mask_refined_binary.png"),
                mask_ref_bin)

    vis_mask_ref = apply_mask_overlay(img_u8, res.mask_refined, viz_cfg)
    cv2.imwrite(os.path.join(out_dir,
                             f"{stem}_step3b_mask_refined_overlay.png"),
                vis_mask_ref)

    base_overlay = vis_mask_ref.copy()

    # step4: 创新 DT（几何 DT + 荧光增强 + 平滑 + 归一化）
    enh_norm = cv2.normalize(res.score, None, 0, 255,
                             cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir,
                             f"{stem}_step4_enhanced_dt_blur_gray.png"),
                enh_norm)

    # step5: 几何 DT（只看几何半径）
    dt_geom_norm = cv2.normalize(res.dt, None, 0, 255,
                                 cv2.NORM_MINMAX).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir,
                             f"{stem}_step5_dt_geom_gray.png"),
                dt_geom_norm)

        # step6: 所有候选峰（黄点，加粗）
    vis_peaks = base_overlay.copy()
    for (y, x) in zip(res.ys0, res.xs0):
        # 半径从 2 -> 4
        cv2.circle(vis_peaks, (int(x), int(y)), 8, (0, 255, 255), -1)
    cv2.imwrite(os.path.join(out_dir,
                             f"{stem}_step6_enhanced_dt_all_candidates.png"),
                vis_peaks)

    # step7: NMS + 区域面积控制后的候选（蓝点，加粗）
    vis_sel = base_overlay.copy()
    for idx in res.selected_idx:
        y = int(res.ys0[idx])
        x = int(res.xs0[idx])
        # 半径从 3 -> 5
        cv2.circle(vis_sel, (int(x), int(y)), 8, (255, 0, 0), -1)
    cv2.imwrite(os.path.join(out_dir,
                             f"{stem}_step7_enhanced_dt_region_nms.png"),
                vis_sel)

    # step8: 最终中心点（红点，加粗）
    vis_centers = base_overlay.copy()
    for (y, x) in res.centers:
        # 半径从 3 -> 5
        cv2.circle(vis_centers, (int(x), int(y)), 8, (0, 0, 255), -1)
    cv2.imwrite(os.path.join(out_dir,
                             f"{stem}_step8_final_centers_overlay.png"),
                vis_centers)

        # step9: 最终圆圈（洋红色粗圈 + 加粗红点）
    vis_circles = base_overlay.copy()

    # 圆圈用洋红色，和绿色 mask 对比度很高
    circle_color = (255, 0, 255)   # BGR: Magenta
    circle_thickness = 8           # 线宽从 1 -> 2
    center_radius = 8             # 中心点从 2 -> 4

    for (y, x), r in zip(res.centers, res.radii):
        r_int = max(1, int(round(float(r))))
        cv2.circle(
            vis_circles,
            (int(x), int(y)),
            r_int,
            circle_color,
            circle_thickness,
        )
        cv2.circle(
            vis_circles,
            (int(x), int(y)),
            center_radius,
            (0, 0, 255),   # 红色中心点
            -1,
        )

    cv2.imwrite(os.path.join(out_dir,
                             f"{stem}_step9_final_circles_overlay.png"),
                vis_circles)


# =============================================================================
# 7) 单张图入口 & main
# =============================================================================

def process_one(img_path: str, cfg: MPTConfig) -> None:
    """
    处理一张图像：
      - 读图 + padding
      - 运行 MPT 检测
      - 保存调试图像和 CSV
    """
    base = os.path.basename(img_path)
    stem, _ = os.path.splitext(base)

    img_raw = read_gray_u8(img_path)

    # 在四周加一圈黑色背景，让靠边的细胞也能完整画圆
    pad = max(0, cfg.paths.pad_border)
    if pad > 0:
        img_u8 = cv2.copyMakeBorder(
            img_raw,
            pad, pad, pad, pad,
            borderType=cv2.BORDER_CONSTANT,
            value=0  # 纯黑背景
        )
    else:
        img_u8 = img_raw

    # 核心检测
    res = run_mpt_detector(img_u8, cfg)

    # 保存调试图像
    save_debug_images(img_u8, res, stem, cfg.paths.out_dir, cfg.viz)

    # 保存中心点 CSV
    csv_path = os.path.join(cfg.paths.out_dir, f"{stem}_MPT_FL_centers.csv")
    save_centers_csv(csv_path, res.centers, res.radii)

    print(f"[MPT-FL] {base}: n_pred={len(res.centers)}, "
          f"T={int(res.T)}, r_med_global={res.r_med:.2f} -> "
          f"{os.path.basename(csv_path)}")
    print(f"调试图像目录: {os.path.abspath(cfg.paths.out_dir)}")


def main() -> None:
    """
    主函数：
      - 使用 USER_CFG 作为唯一的参数来源
      - 自动选择要处理的图像
    """
    cfg = USER_CFG  # 关键：只用上面的配置，不再在 main 里覆写任何参数

    os.makedirs(cfg.paths.out_dir, exist_ok=True)

    # 选择要处理的图像
    if cfg.paths.single_image_path is not None:
        img_path = cfg.paths.single_image_path
    else:
        exts = ("*.png", "*.PNG", "*.jpg", "*.JPG",
                "*.tif", "*.tiff", "*.TIF", "*.TIFF")
        img_list: List[str] = []
        for e in exts:
            img_list.extend(glob.glob(os.path.join(cfg.paths.image_dir, e)))
        img_list = sorted(img_list)
        if not img_list:
            print(f"[WARN] 在 {cfg.paths.image_dir} 没找到图片")
            return
        img_path = img_list[0]

    print(f"[INFO] 处理图像: {img_path}")
    process_one(img_path, cfg)

    # 打印当前所有关键参数（方便记录实验条件）
    print("\n=== 当前配置 (来自 USER_CFG) ===")
    print(f"阈值: use_minpeak_thresh={cfg.thr.use_minpeak_thresh}, "
          f"fixed_thresh={cfg.thr.fixed_thresh}")
    print(f"DT: smooth_fac={cfg.dt.smooth_fac}, use_dt_smooth={cfg.dt.use_dt_smooth}, "
          f"gamma={cfg.dt.gamma}, rmin_fac_hp={cfg.dt.rmin_fac_hp}, tau_r={cfg.dt.tau_r}, "
          f"use_hill_climb={cfg.dt.use_hill_climb}")
    print(f"区域: cell_area_factor={cfg.dt.cell_area_factor}, "
          f"intra_nms_kclose={cfg.dt.intra_nms_kclose}")
    print(f"联合 DT 参数: alpha_dt={cfg.joint.alpha_dt}, alpha_int={cfg.joint.alpha_int}")
    print(f"pad_border={cfg.paths.pad_border}, "
          f"save_debug={cfg.viz.save_debug}, mask_alpha={cfg.viz.mask_alpha}")


if __name__ == "__main__":
    main()
