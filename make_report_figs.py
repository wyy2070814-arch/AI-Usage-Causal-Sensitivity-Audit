"""
Generate 4 spacious, publication-grade, zero-overlap figures for Project 1's plain-LaTeX PDF report.
All numbers are strictly sourced from:
  1. Original revised final paper (`人工智能工具使用与创新创业意愿_修订终稿.pdf`, Tables 4-14)
  2. Verified Phase-2 audit results (`audit_results.json`)
"""

import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE_DIR = Path(__file__).resolve().parent
AUDIT_JSON = BASE_DIR / "audit_results.json"
FIG_DIR = BASE_DIR
FIG_DIR.mkdir(parents=True, exist_ok=True)

with open(AUDIT_JSON, "r", encoding="utf-8") as f:
    AUDIT = json.load(f)

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "axes.edgecolor": "#4B5563",
    "axes.linewidth": 0.85,
    "xtick.color": "#1F2937",
    "ytick.color": "#1F2937",
    "text.color": "#111827",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

NAVY = "#1F3A5F"
TEAL = "#2A7B76"
RUST = "#B84A39"
AMBER = "#C58B2B"
SLATE = "#64748B"


def fig1_efa_and_tasks():
    """Fig 1: (a) 13x3 Promax EFA Loading Heatmap (Table 5); (b) Task-level HC3 Forest Plot (Table 11)."""
    loadings = np.array([
        [ 0.805, -0.019, -0.044],
        [ 0.761, -0.040,  0.069],
        [ 0.731,  0.081,  0.002],
        [ 0.694,  0.009,  0.010],
        [ 0.000,  0.797,  0.011],
        [ 0.092,  0.737, -0.046],
        [-0.036,  0.808,  0.053],
        [-0.040,  0.831,  0.014],
        [ 0.057,  0.105,  0.676],
        [-0.028,  0.032,  0.769],
        [-0.049,  0.092,  0.758],
        [-0.005, -0.074,  0.858],
        [ 0.060, -0.060,  0.813],
    ])
    item_labels = [f"Q{i}" for i in range(8, 21)]
    factor_labels = ["AI应用水平 (X)", "自我效能感 (M)", "创新创业意愿 (Y)"]

    tasks = [
        ("商业策划与市场调研", 0.369, 0.103, 0.005, True),
        ("创意构思与头脑风暴", 0.358, 0.095, 0.003, True),
        ("搜集资料与整理文献", 0.254, 0.092, 0.067, False),
        ("撰写报告、论文及文献", 0.237, 0.096, 0.126, False),
        ("编程、数据与统计分析", 0.161, 0.098, 0.806, False),
        ("学习课程与解答问题", 0.049, 0.096, 1.000, False),
        ("其他任务", -0.205, 0.205, 1.000, False),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.9), gridspec_kw={"width_ratios": [1.0, 1.25]}, constrained_layout=True)

    # Panel (a)
    im = ax1.imshow(loadings, cmap="RdBu_r", vmin=-0.35, vmax=0.95, aspect="auto")
    ax1.set_xticks(range(3))
    ax1.set_xticklabels(factor_labels, fontsize=9.5)
    ax1.set_yticks(range(13))
    ax1.set_yticklabels(item_labels, fontsize=8.8)
    for i in range(13):
        for j in range(3):
            val = loadings[i, j]
            txt_col = "white" if val > 0.55 else "#1F2937"
            fw = "bold" if val > 0.55 else "normal"
            ax1.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=8.0, color=txt_col, fontweight=fw)
    # Subtle horizontal dividers between constructs
    ax1.axhline(3.5, color="#374151", lw=1.0, ls="--", alpha=0.6)
    ax1.axhline(7.5, color="#374151", lw=1.0, ls="--", alpha=0.6)
    cbar = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.03)
    cbar.ax.tick_params(labelsize=8.2)
    cbar.set_label("Promax 因子模式载荷", fontsize=8.8)
    ax1.set_title("(a) 13项核心题项探索性因子载荷结构（表5）", fontsize=10.5, fontweight="bold", pad=8)

    # Panel (b)
    y_pos = np.arange(len(tasks))
    for idx, (name, b, se, p_holm, sig) in enumerate(tasks):
        col = TEAL if sig else SLATE
        ci = 1.96 * se
        ax2.errorbar(b, idx, xerr=ci, fmt="o", color=col, ecolor=col, elinewidth=2.0, capsize=4, markersize=6.5)
        p_txt = f"p={p_holm:.3f}*" if sig else f"p={p_holm:.3f}"
        ax2.text(b + ci + 0.025, idx, f"B={b:+.3f} ({p_txt})", va="center", ha="left", fontsize=8.4,
                 color=col, fontweight="bold" if sig else "normal")

    ax2.axvline(0.0, color=RUST, ls="--", lw=1.1, alpha=0.8)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([t[0] for t in tasks], fontsize=9.2)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.70, 0.98)
    ax2.set_xlabel("对创新创业意愿 Y 的条件回归系数 B 及 95% HC3 置信区间", fontsize=9.2)
    ax2.set_title("(b) 七类实际使用任务与意愿的条件关联（Holm校正）", fontsize=10.5, fontweight="bold", pad=8)
    ax2.grid(axis="x", color="#E5E7EB", lw=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    out = FIG_DIR / "fig1_efa_and_tasks.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


def fig2_mediation_and_imai():
    """Fig 2: (a) 6-specification Bootstrap indirect effect forest plot; (b) Imai-Keele-Yamamoto ACME(rho)."""
    specs = [
        ("未调整主模型 (n=380)", 0.220, 0.163, 0.287, SLATE),
        ("背景调整主分析 (n=380)", 0.185, 0.128, 0.250, NAVY),
        ("经历改二分类 (n=380)", 0.197, 0.139, 0.262, NAVY),
        ("排除“其他”年级 (n=376)", 0.183, 0.126, 0.246, NAVY),
        ("去除一份重复答卷 (n=379)", 0.185, 0.126, 0.249, NAVY),
        ("排除质量标记并集 (n=307)", 0.103, 0.057, 0.159, RUST),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7), constrained_layout=True)

    # Panel (a)
    y_pos = np.arange(len(specs))
    for i, (lbl, est, lo, hi, col) in enumerate(specs):
        ax1.errorbar(est, i, xerr=[[est - lo], [hi - est]], fmt="s" if col == RUST else "o",
                     color=col, ecolor=col, elinewidth=2.1, capsize=4.5, markersize=6.5)
        ax1.text(hi + 0.008, i, f"{est:.3f} [{lo:.3f}, {hi:.3f}]", va="center", ha="left",
                 fontsize=8.3, color=col, fontweight="bold" if col in (NAVY, RUST) else "normal")
    ax1.axvline(0.0, color="#6B7280", ls="--", lw=1.0)
    ax1.axvline(0.185, color=NAVY, ls=":", lw=1.0, alpha=0.55)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels([s[0] for s in specs], fontsize=9.0)
    ax1.invert_yaxis()
    ax1.set_xlim(-0.02, 0.43)
    ax1.set_xlabel("经由自我效能感的统计间接效应 ab（5000次 Bootstrap 95% CI）", fontsize=9.0)
    ax1.set_title("(a) 不同样本处理与编码设定下的间接效应稳健性", fontsize=10.5, fontweight="bold", pad=8)
    ax1.grid(axis="x", color="#E5E7EB", lw=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Imai-Keele-Yamamoto ACME(rho)
    imai = AUDIT["imai_2010_mediation_sensitivity"]
    a_hat, b_hat = 0.485, 0.381
    se_a, se_b = 0.053, 0.051
    s2, s3 = imai["sigma2_adj"], imai["sigma3_tilde_adj"]
    rhos = np.linspace(-0.55, 0.65, 241)
    acme, lo_c, hi_c = [], [], []
    for r in rhos:
        br = b_hat - (s3 / s2) * (r / math.sqrt(1.0 - r * r))
        est = a_hat * br
        se_br = se_b / math.sqrt(1.0 - r * r)
        se_e = math.sqrt((br * se_a) ** 2 + (a_hat * se_br) ** 2)
        acme.append(est)
        lo_c.append(est - 1.96 * se_e)
        hi_c.append(est + 1.96 * se_e)
    acme, lo_c, hi_c = np.array(acme), np.array(lo_c), np.array(hi_c)

    ax2.plot(rhos, acme, color=NAVY, lw=2.3, label="调整模型点估计 ACME($\\rho$)")
    ax2.fill_between(rhos, lo_c, hi_c, color=TEAL, alpha=0.20, label="95% HC3 置信带")
    ax2.axhline(0.0, color="#4B5563", ls="--", lw=1.0)
    # Shaded breakdown interval for strict subset n=307
    ax2.axvspan(imai["rho_star_strict_all_b_bound"], imai["rho_star_strict_split_bound"],
                color=AMBER, alpha=0.18, label=f"严格样本崩溃区 [{imai['rho_star_strict_all_b_bound']:.2f}, {imai['rho_star_strict_split_bound']:.2f}]")
    ax2.axvline(imai["rho_star_ols"], color=RUST, ls=":", lw=1.6, label=f"全样本归零点 $\\rho^*={imai['rho_star_ols']:.3f}$")
    ax2.axvline(imai["rho_ci95_crosses_zero"], color=AMBER, ls="-.", lw=1.4, label=f"95% CI 触零点 $\\rho={imai['rho_ci95_crosses_zero']:.2f}$")

    ax2.set_xlim(-0.55, 0.65)
    ax2.set_ylim(-0.22, 0.56)
    ax2.set_xlabel("未观测中介-结果残差相关性 $\\rho = \\mathrm{Corr}(\\varepsilon_2, \\varepsilon_3)$", fontsize=9.0)
    ax2.set_ylabel("混杂修正后的间接效应 ACME($\\rho$)", fontsize=9.0)
    ax2.set_title("(b) Imai–Keele–Yamamoto 中介未观测混杂敏感性", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(fontsize=8.0, loc="lower left", frameon=True, framealpha=0.95)
    ax2.grid(color="#E5E7EB", lw=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    out = FIG_DIR / "fig2_mediation_and_imai.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


def fig3_ovb_contours():
    """Fig 3: Side-by-side Cinelli-Hazlett OVB contours for Path b (M->Y|X,C) and Path c' (X->Y|M,C)."""
    ovb = AUDIT["cinelli_hazlett_2020_ovb"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.7), constrained_layout=True)

    configs = [
        (ax1, "b", 0.381, 0.051, 365, [0.0, 0.10, 0.20, 0.30],
         "(a) 中介后半段路径 $b$ ($M\\to Y\\mid X,C$, HC3)", "未观测混杂对自我效能感 $M$ 的偏 $R^2$"),
        (ax2, "cp", 0.295, 0.058, 365, [0.0, 0.08, 0.16, 0.24],
         "(b) 直接路径 $c'$ ($X\\to Y\\mid M,C$, HC3)", "未观测混杂对应用水平 $X$ 的偏 $R^2$"),
    ]
    r2_grid = np.linspace(0.002, 0.48, 140)
    R_dz, R_yz = np.meshgrid(r2_grid, r2_grid)

    for ax, key, est, se, df, levels, title, xlabel in configs:
        bias = se * math.sqrt(df) * np.sqrt((R_yz * R_dz) / (1.0 - R_dz))
        B_adj = est - bias
        cols = [RUST, AMBER, TEAL, NAVY]
        lws = [2.1, 1.35, 1.35, 1.35]
        cs = ax.contour(R_dz, R_yz, B_adj, levels=levels, colors=cols, linewidths=lws)
        ax.clabel(cs, inline=True, fontsize=8.5, fmt="%.2f", inline_spacing=8)

        rv = ovb[key]["HC3"]["RV_q1"]
        rv_a = ovb[key]["HC3"]["RV_q1_alpha005"]
        ax.scatter([rv], [rv], color=RUST, s=52, zorder=6, label=f"归零稳健值 $RV_{{q=1}} = {rv*100:.1f}\\%$")
        ax.scatter([rv_a], [rv_a], color=AMBER, s=50, marker="s", zorder=6,
                   label=f"显著性边界 $RV_{{q=1,\\alpha=0.05}} = {rv_a*100:.1f}\\%$")
        # Reference diagonal dashed line
        ax.plot([0, 0.48], [0, 0.48], color="#9CA3AF", ls=":", lw=0.9)
        ax.set_xlim(0.0, 0.48)
        ax.set_ylim(0.0, 0.48)
        ax.set_xlabel(xlabel, fontsize=9.0)
        ax.set_ylabel("未观测混杂对创新创业意愿 $Y$ 的偏 $R^2$", fontsize=9.0)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        ax.legend(fontsize=8.3, loc="upper right", frameon=True, framealpha=0.95)
        ax.grid(color="#E5E7EB", lw=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    out = FIG_DIR / "fig3_ovb_contours.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


def fig4_contamination_and_power():
    """Fig 4: (a) Careless-response inflation curve + CMB comparison; (b) Prospective longitudinal power curve."""
    sweep = AUDIT["reliability_and_cmb_stress_test"]["contamination_sweep"]
    regimes = AUDIT["reliability_and_cmb_stress_test"]["stress_regimes"]
    pwr = AUDIT["longitudinal_power_curve"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), constrained_layout=True)

    # Panel (a)
    xs = [d["contamination_pct"] for d in sweep]
    ys = [d["ab_mean"] for d in sweep]
    ylo = [d["ab_q05"] for d in sweep]
    yhi = [d["ab_q95"] for d in sweep]

    ax1.plot(xs, ys, "-o", color=NAVY, lw=2.2, ms=6, label="潜变量蒙特卡洛均值（基于表5载荷）")
    ax1.fill_between(xs, ylo, yhi, color=TEAL, alpha=0.18, label="90% 仿真分位包络")
    ax1.axhline(0.103, color=TEAL, ls="--", lw=1.3, label="原稿严格样本实测 (n=307: 0.103)")
    ax1.axhline(0.185, color=RUST, ls="--", lw=1.3, label="原稿全样本实测 (n=380: 0.185)")
    ax1.axvline(19.21, color="#6B7280", ls=":", lw=1.3, label="实测质量标记比例 (73/380 = 19.2%)")

    ax1.set_xlim(-1, 26.5)
    ax1.set_ylim(0.045, 0.285)
    ax1.set_xlabel("连续同值与短时敷衍作答占比（%）", fontsize=9.2)
    ax1.set_ylabel("估计统计间接效应 $\\widehat{ab}$", fontsize=9.2)
    ax1.set_title("(a) 低质量作答对间接效应的膨胀机制仿真", fontsize=10.5, fontweight="bold", pad=8)
    ax1.legend(fontsize=7.9, loc="upper left", frameon=True, framealpha=0.95)
    ax1.grid(color="#E5E7EB", lw=0.8)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): CMB comparison bars + longitudinal power inset? No—keep ZERO clutter!
    # Clean longitudinal power curve with explicit annotation of n=150 (95% power) and n=200 (99% power)
    ns = [d["n"] for d in pwr]
    ps = [d["power_ab_010"] * 100.0 for d in pwr]
    ax2.plot(ns, ps, "-o", color=TEAL, lw=2.3, ms=6.5, label="统计检验功效（目标保守效应 $ab=0.102$）")
    ax2.axhline(80.0, color=AMBER, ls="--", lw=1.2, label="常规 80% 功效基准")
    ax2.axhline(95.0, color=NAVY, ls=":", lw=1.2, label="高把握 95% 功效基准")
    ann_cfg = {
        100: ((12, -3), "left"),
        150: ((-8, 6), "right"),
        200: ((8, -14), "left"),
        300: ((0, -15), "center"),
    }
    for n_pt, p_pt in zip(ns, ps):
        if n_pt in ann_cfg:
            xy_off, ha_align = ann_cfg[n_pt]
            ax2.annotate(f"{p_pt:.1f}%", (n_pt, p_pt), textcoords="offset points", xytext=xy_off,
                         ha=ha_align, fontsize=8.5, fontweight="bold", color=NAVY)
    ax2.set_xlim(85, 520)
    ax2.set_ylim(66, 105)
    ax2.set_xlabel("后续纵向随访有效样本量 $n$", fontsize=9.2)
    ax2.set_ylabel("双侧 $\\alpha=0.05$ 统计检验功效（%）", fontsize=9.2)
    ax2.set_title("(b) 保守效应下的后续纵向实验样本量功效曲线", fontsize=10.5, fontweight="bold", pad=8)
    ax2.legend(fontsize=8.2, loc="lower right", frameon=True, framealpha=0.95)
    ax2.grid(color="#E5E7EB", lw=0.8)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    cmb10 = regimes["clean_307_plus_10pct_CMB"]["ab_mean"]
    cmb20 = regimes["clean_307_plus_20pct_CMB"]["ab_mean"]
    ax2.text(280, 84.2, f"注：10% / 20% 共同方法方差 (CMB)\n会将基线 ab=0.097 虚高至 {cmb10:.3f} / {cmb20:.3f}，\n后续设计宜采用跨时点测量规避。",
             fontsize=8.0, color="#374151", bbox=dict(boxstyle="round,pad=0.35", fc="#F9FAFB", ec="#D1D5DB", lw=0.8))

    out = FIG_DIR / "fig4_contamination_and_power.png"
    fig.savefig(out, dpi=240)
    plt.close(fig)
    return out


def main():
    paths = [
        fig1_efa_and_tasks(),
        fig2_mediation_and_imai(),
        fig3_ovb_contours(),
        fig4_contamination_and_power(),
    ]
    for p in paths:
        print("Saved:", p)


if __name__ == "__main__":
    main()
