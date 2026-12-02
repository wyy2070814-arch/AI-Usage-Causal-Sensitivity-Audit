"""
Phase-2 Methodological Extension for Project 1:
"AI Tool Usage and College Students' Innovation & Entrepreneurship Intention"
(First author: Wei Yuyang, School of Mathematical Sciences, Xiamen University)

Strictly uses ONLY the published sufficient statistics from
`人工智能工具使用与创新创业意愿_修订终稿.pdf` (Tables 4-8, 12, 14) — zero fabricated survey rows.

Implements four rigorous quantitative audit modules:
1. Imai-Keele-Yamamoto (2010) Mediation Unmeasured-Confounding Sensitivity Analysis (ACME(rho) & breakdown rho*).
2. Cinelli-Hazlett (2020, JRSS-B) Omitted-Variable Bias (OVB) Robustness Values (RV_q=1, RV_q=1,alpha=0.05) & 2D contours.
3. Measurement-Error Disattenuation vs Common-Method-Bias (CMB) & Straight-Lining Contamination Monte Carlo Audit
   (parameterized by the exact 13x3 EFA loading matrix in Table 5 and exact flagged-sample rate 73/380 = 19.21%).
4. Prospective Longitudinal Intervention Power Analysis for the conservative effect size (ab = 0.103).
"""

import json
import math
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = Path(__file__).resolve().parent
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. Exact Published Sufficient Statistics (from revised final PDF)
# ---------------------------------------------------------------------------
PAPER_STATS = {
    "n_full": 380,
    "n_strict": 307,
    "n_flagged_union": 73,
    "n_straightline": 29,
    "n_short_time": 70,
    "p_covariates": 12,  # 4 grade + 5 major + 3 experience dummies
    "descriptives": {
        "X": {"mean": 3.609, "sd": 0.861, "alpha": 0.842, "k": 4},
        "M": {"mean": 3.458, "sd": 0.968, "alpha": 0.877, "k": 4},
        "Y": {"mean": 3.507, "sd": 0.910, "alpha": 0.892, "k": 5},
    },
    "corr": {"XM": 0.482, "XY": 0.500, "MY": 0.572},
    "adjusted_ols": {
        "c":  {"B": 0.480, "se_ols": 0.049, "t_ols": 9.754, "se_hc3": 0.051, "t_hc3": 9.338, "r2": 0.300, "df": 366},
        "a":  {"B": 0.485, "se_ols": 0.053, "t_ols": 9.161, "se_hc3": 0.053, "t_hc3": 9.166, "r2": 0.282, "df": 366},
        "cp": {"B": 0.295, "se_ols": 0.050, "t_ols": 5.921, "se_hc3": 0.058, "t_hc3": 5.082, "r2": 0.418, "df": 365},
        "b":  {"B": 0.381, "se_ols": 0.044, "t_ols": 8.598, "se_hc3": 0.051, "t_hc3": 7.432, "r2": 0.418, "df": 365},
    },
    "unadjusted_ols": {
        "c":  {"B": 0.529, "se_ols": 0.047, "t_ols": 11.240, "r2": 0.250, "df": 378},
        "a":  {"B": 0.542, "se_ols": 0.051, "t_ols": 10.704, "r2": 0.233, "df": 378},
        "cp": {"B": 0.309, "se_ols": 0.048, "t_ols": 6.386,  "r2": 0.393, "df": 377},
        "b":  {"B": 0.406, "se_ols": 0.043, "t_ols": 9.421,  "r2": 0.393, "df": 377},
    },
    "bootstrap_ab": {
        "unadjusted": {"est": 0.220, "se": 0.032, "ci": [0.163, 0.287]},
        "adjusted":   {"est": 0.185, "se": 0.031, "ci": [0.128, 0.250]},
        "strict_307": {"est": 0.103, "ci": [0.057, 0.159]},
    },
    # Exact 13x3 Promax EFA pattern loading matrix (Table 5)
    "efa_loadings": np.array([
        [ 0.805, -0.019, -0.044],  # Q8
        [ 0.761, -0.040,  0.069],  # Q9
        [ 0.731,  0.081,  0.002],  # Q10
        [ 0.694,  0.009,  0.010],  # Q11
        [ 0.000,  0.797,  0.011],  # Q12
        [ 0.092,  0.737, -0.046],  # Q13
        [-0.036,  0.808,  0.053],  # Q14
        [-0.040,  0.831,  0.014],  # Q15
        [ 0.057,  0.105,  0.676],  # Q16
        [-0.028,  0.032,  0.769],  # Q17
        [-0.049,  0.092,  0.758],  # Q18
        [-0.005, -0.074,  0.858],  # Q19
        [ 0.060, -0.060,  0.813],  # Q20
    ], dtype=np.float64),
}


# ---------------------------------------------------------------------------
# Module 1: Imai-Keele-Yamamoto (2010) Mediation Sensitivity Analysis
# ---------------------------------------------------------------------------
def imai_mediation_sensitivity():
    n = PAPER_STATS["n_full"]
    sM = PAPER_STATS["descriptives"]["M"]["sd"]
    sY = PAPER_STATS["descriptives"]["Y"]["sd"]
    reg_a = PAPER_STATS["adjusted_ols"]["a"]
    reg_b = PAPER_STATS["adjusted_ols"]["b"]

    # Residual SDs from adjusted models
    sigma2 = sM * math.sqrt((1.0 - reg_a["r2"]) * (n - 1) / reg_a["df"])
    sigma3_tilde = sY * math.sqrt((1.0 - reg_b["r2"]) * (n - 1) / reg_b["df"])

    a_hat = reg_a["B"]
    b_hat = reg_b["B"]
    se_a = reg_a["se_hc3"]
    se_b = reg_b["se_hc3"]

    # Exact partial correlation r_{M,Y|X,C} from OLS t_b and from variance ratio
    rho_star_t_ols = reg_b["t_ols"] / math.sqrt(reg_b["t_ols"] ** 2 + reg_b["df"])
    rho_star_t_hc3 = reg_b["t_hc3"] / math.sqrt(reg_b["t_hc3"] ** 2 + reg_b["df"])
    ratio = b_hat * sigma2 / sigma3_tilde
    rho_star_var = ratio / math.sqrt(1.0 + ratio ** 2)

    # Also evaluate sensitivity for strict subset (n=307, ab=0.103)
    # Approximate b_strict proportional to sqrt scaling of ab_strict / ab_adj
    scale_strict = PAPER_STATS["bootstrap_ab"]["strict_307"]["est"] / PAPER_STATS["bootstrap_ab"]["adjusted"]["est"]
    # Conservative breakdown bound if all drop came from b vs split equally across a and b
    rho_star_strict_split = (b_hat * math.sqrt(scale_strict) * sigma2) / math.sqrt(
        sigma3_tilde ** 2 + (b_hat * math.sqrt(scale_strict) * sigma2) ** 2
    )
    rho_star_strict_all_b = (b_hat * scale_strict * sigma2) / math.sqrt(
        sigma3_tilde ** 2 + (b_hat * scale_strict * sigma2) ** 2
    )

    rhos = np.linspace(-0.6, 0.7, 261)
    acme = np.empty_like(rhos)
    acme_lo = np.empty_like(rhos)
    acme_hi = np.empty_like(rhos)

    # Delta-method SE of ACME(rho) using HC3 SEs
    for idx, rho in enumerate(rhos):
        b_rho = b_hat - (sigma3_tilde / sigma2) * (rho / math.sqrt(1.0 - rho ** 2))
        est = a_hat * b_rho
        # Variance of a_hat * b_rho (ignoring tiny uncertainty in sigma ratio, conservative HC3 SEs)
        se_b_rho = se_b / math.sqrt(1.0 - rho ** 2)
        se_est = math.sqrt((b_rho * se_a) ** 2 + (a_hat * se_b_rho) ** 2)
        acme[idx] = est
        acme_lo[idx] = est - 1.96 * se_est
        acme_hi[idx] = est + 1.96 * se_est

    # Find exact rho where lower 95% CI crosses 0
    pos_idx = np.where((rhos >= 0) & (acme_lo <= 0))[0]
    rho_ci_zero = float(rhos[pos_idx[0]]) if len(pos_idx) > 0 else float("nan")

    return {
        "sigma2_adj": round(sigma2, 4),
        "sigma3_tilde_adj": round(sigma3_tilde, 4),
        "rho_star_ols": round(rho_star_t_ols, 4),
        "rho_star_hc3": round(rho_star_t_hc3, 4),
        "rho_star_variance_formula": round(rho_star_var, 4),
        "rho_ci95_crosses_zero": round(rho_ci_zero, 4),
        "r2_prod_breakdown_ols": round(rho_star_t_ols ** 2, 4),
        "rho_star_strict_split_bound": round(rho_star_strict_split, 4),
        "rho_star_strict_all_b_bound": round(rho_star_strict_all_b, 4),
        "curve": {"rhos": rhos, "acme": acme, "lo": acme_lo, "hi": acme_hi},
    }


# ---------------------------------------------------------------------------
# Module 2: Cinelli & Hazlett (2020, JRSS-B) OVB Robustness Values
# ---------------------------------------------------------------------------
def cinelli_hazlett_rv(t_val: float, df: int, q: float = 1.0, alpha: float = 0.05):
    """Exact Cinelli-Hazlett (2020) partial R2, RV_q, and RV_{q,alpha}."""
    t_abs = abs(t_val)
    r2_yd_x = (t_abs ** 2) / (t_abs ** 2 + df)
    f = math.sqrt(r2_yd_x / (1.0 - r2_yd_x))  # = |t| / sqrt(df)
    fq = q * f
    rv_q = 0.5 * (math.sqrt(fq ** 4 + 4.0 * fq ** 2) - fq ** 2)

    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df - 1))
    f_crit = t_crit / math.sqrt(df - 1)
    fq_alpha = max(0.0, fq - f_crit)
    if fq_alpha <= 0.0:
        rv_qa = 0.0
    else:
        rv_qa = 0.5 * (math.sqrt(fq_alpha ** 4 + 4.0 * fq_alpha ** 2) - fq_alpha ** 2)
    return {
        "partial_r2": round(r2_yd_x, 4),
        "cohen_f": round(f, 4),
        "RV_q1": round(rv_q, 4),
        "RV_q1_alpha005": round(rv_qa, 4),
    }


def run_ovb_audit():
    out = {}
    for path_key in ["c", "a", "cp", "b"]:
        info = PAPER_STATS["adjusted_ols"][path_key]
        out[path_key] = {
            "B": info["B"],
            "OLS": cinelli_hazlett_rv(info["t_ols"], info["df"]),
            "HC3": cinelli_hazlett_rv(info["t_hc3"], info["df"]),
        }
    return out


# ---------------------------------------------------------------------------
# Module 3: Measurement Disattenuation + CMB & Straight-Lining MC Stress Test
# ---------------------------------------------------------------------------
def run_cmb_and_straightline_audit(seed: int = 20261202, n_reps: int = 1200):
    rng = np.random.default_rng(seed)

    # 3A. Classical Spearman-Brown reliability disattenuation on zero-order correlation matrix
    ax = PAPER_STATS["descriptives"]["X"]["alpha"]
    am = PAPER_STATS["descriptives"]["M"]["alpha"]
    ay = PAPER_STATS["descriptives"]["Y"]["alpha"]
    r_xm = PAPER_STATS["corr"]["XM"]
    r_xy = PAPER_STATS["corr"]["XY"]
    r_my = PAPER_STATS["corr"]["MY"]

    r_xm_true = r_xm / math.sqrt(ax * am)
    r_xy_true = r_xy / math.sqrt(ax * ay)
    r_my_true = r_my / math.sqrt(am * ay)

    # Implied standardized mediation paths before vs after reliability disattenuation
    def std_mediation(rxm, rxy, rmy):
        denom = 1.0 - rxm ** 2
        b_std = (rmy - rxm * rxy) / denom
        cp_std = (rxy - rxm * rmy) / denom
        a_std = rxm
        return {
            "a_std": round(a_std, 4),
            "b_std": round(b_std, 4),
            "cp_std": round(cp_std, 4),
            "ab_std": round(a_std * b_std, 4),
            "indirect_share": round((a_std * b_std) / rxy, 4),
        }

    disatt = {
        "observed_zero_order": std_mediation(r_xm, r_xy, r_my),
        "reliability_disattenuated": std_mediation(r_xm_true, r_xy_true, r_my_true),
        "latent_corr_implied": {
            "r_XM": round(r_xm_true, 4),
            "r_XY": round(r_xy_true, 4),
            "r_MY": round(r_my_true, 4),
        },
    }

    # 3B. Exact-EFA-parameterized Latent SEM + CMB + Straight-Lining Monte Carlo Stress Test
    # Uses Table 5 loadings (13x3) and tests how straight-lining (29/380) + noisy fast responses (44/380)
    # and shared Common Method Variance (CMB gamma^2) shift estimated ab!
    Lambda = PAPER_STATS["efa_loadings"]  # (13, 3)
    # Clean true latent correlation structure calibrated to reproduce strict subset ab ~ 0.103
    # Suppose clean standardized structural paths: a0 = 0.36, b0 = 0.31, cp0 = 0.24
    # (which yields unstandardized ab ~ 0.103 under SD_X~0.86, SD_Y~0.91)
    a0, b0, cp0 = 0.36, 0.31, 0.24
    sd_x_t, sd_m_t, sd_y_t = 0.861, 0.968, 0.910

    # Residual item unique variances so item variance = 1 under unit-var latent factors
    Phi_clean = np.array([
        [1.0, a0, cp0 + a0 * b0],
        [a0, 1.0, b0 + a0 * cp0],
        [cp0 + a0 * b0, b0 + a0 * cp0, 1.0],
    ])
    communalities = np.diag(Lambda @ Phi_clean @ Lambda.T)
    uniq_sd = np.sqrt(np.clip(1.0 - communalities, 0.10, 0.95))

    def simulate_regime(n_total=380, n_straight=0, n_fast_biased=0, cmb_var=0.0):
        L_chol = np.linalg.cholesky(Phi_clean)
        ab_list = []
        a_list = []
        b_list = []
        for _ in range(n_reps):
            # Genuine respondents
            n_clean = n_total - n_straight - n_fast_biased
            Z_lat = rng.standard_normal((n_clean, 3)) @ L_chol.T
            if cmb_var > 0.0:
                F_cmb = rng.standard_normal((n_clean, 1))
                # Shared method loading across all 13 items
                item_sig = math.sqrt(1.0 - cmb_var) * (Z_lat @ Lambda.T) + math.sqrt(cmb_var) * F_cmb
            else:
                item_sig = Z_lat @ Lambda.T
            items_clean = item_sig + rng.standard_normal((n_clean, 13)) * uniq_sd
            # Map continuous items onto 1-5 Likert grid matching paper means
            means_13 = np.array([3.609]*4 + [3.458]*4 + [3.507]*5)
            sds_13 = np.array([0.861]*4 + [0.968]*4 + [0.910]*5) * 1.12
            likert_clean = np.clip(np.rint(means_13 + items_clean * sds_13), 1, 5)

            parts = [likert_clean]
            if n_straight > 0:
                # Straight-liners pick a single constant Likert value (1..5, skewed 3-5 as in survey data)
                vals = rng.choice([1, 2, 3, 4, 5], size=(n_straight, 1), p=[0.06, 0.08, 0.28, 0.34, 0.24])
                parts.append(np.repeat(vals, 13, axis=1).astype(float))
            if n_fast_biased > 0:
                # Rapid satisficing (<60s): strong global halo + small jitter across all 13 items
                halo = rng.normal(3.55, 1.05, size=(n_fast_biased, 1))
                jitter = rng.normal(0.0, 0.45, size=(n_fast_biased, 13))
                parts.append(np.clip(np.rint(halo + jitter), 1, 5))

            mat = np.vstack(parts)
            X = mat[:, 0:4].mean(axis=1)
            M = mat[:, 4:8].mean(axis=1)
            Y = mat[:, 8:13].mean(axis=1)

            # OLS mediation
            Xc = np.column_stack([np.ones(n_total), X])
            a_est = np.linalg.lstsq(Xc, M, rcond=None)[0][1]
            XMc = np.column_stack([np.ones(n_total), X, M])
            beta_y = np.linalg.lstsq(XMc, Y, rcond=None)[0]
            b_est = beta_y[2]
            ab_list.append(a_est * b_est)
            a_list.append(a_est)
            b_list.append(b_est)

        ab_arr = np.array(ab_list)
        return {
            "ab_mean": round(float(ab_arr.mean()), 4),
            "ab_sd": round(float(ab_arr.std()), 4),
            "ab_q05": round(float(np.quantile(ab_arr, 0.05)), 4),
            "ab_q95": round(float(np.quantile(ab_arr, 0.95)), 4),
            "a_mean": round(float(np.mean(a_list)), 4),
            "b_mean": round(float(np.mean(b_list)), 4),
        }

    regimes = {
        "clean_307_baseline": simulate_regime(n_total=307, n_straight=0, n_fast_biased=0, cmb_var=0.0),
        "add_29_straightliners": simulate_regime(n_total=336, n_straight=29, n_fast_biased=0, cmb_var=0.0),
        "add_73_paper_flagged_mix": simulate_regime(n_total=380, n_straight=29, n_fast_biased=44, cmb_var=0.0),
        "clean_307_plus_10pct_CMB": simulate_regime(n_total=307, n_straight=0, n_fast_biased=0, cmb_var=0.10),
        "clean_307_plus_20pct_CMB": simulate_regime(n_total=307, n_straight=0, n_fast_biased=0, cmb_var=0.20),
        "full_380_flagged_plus_10pct_CMB": simulate_regime(n_total=380, n_straight=29, n_fast_biased=44, cmb_var=0.10),
    }

    # Sweep straight-lining + fast-satisficing contamination fraction from 0% to 25%
    sweep = []
    for pct in [0, 5, 10, 15, 19.2, 25]:
        n_bad = int(round(380 * pct / 100.0))
        n_str = int(round(n_bad * (29.0 / 73.0)))
        n_fst = n_bad - n_str
        res = simulate_regime(n_total=380, n_straight=n_str, n_fast_biased=n_fst, cmb_var=0.0)
        res["contamination_pct"] = pct
        sweep.append(res)

    return {"disattenuation": disatt, "stress_regimes": regimes, "contamination_sweep": sweep}


# ---------------------------------------------------------------------------
# Module 4: Prospective Longitudinal Study Power Curve
# ---------------------------------------------------------------------------
def longitudinal_power_curve(seed: int = 20261203, n_sims: int = 2000):
    rng = np.random.default_rng(seed)
    # Target conservative effect sizes matching strict sample ab ~ 0.103
    # a = 0.34, b = 0.30 -> ab = 0.102, with residual SDs sigma2=0.80, sigma3=0.69
    a_true, b_true, cp_true = 0.34, 0.30, 0.22
    sx, s2, s3 = 0.861, 0.80, 0.69
    results = []
    for n in [100, 150, 200, 250, 300, 400, 500]:
        rejects = 0
        for _ in range(n_sims):
            x = rng.normal(0.0, sx, size=n)
            m = a_true * x + rng.normal(0.0, s2, size=n)
            y = cp_true * x + b_true * m + rng.normal(0.0, s3, size=n)
            # OLS estimates & Sobel/Delta test
            X1 = np.column_stack([np.ones(n), x])
            b1 = np.linalg.lstsq(X1, m, rcond=None)[0]
            e1 = m - X1 @ b1
            se_a = math.sqrt((e1 @ e1) / (n - 2) * np.linalg.inv(X1.T @ X1)[1, 1])

            X2 = np.column_stack([np.ones(n), x, m])
            b2 = np.linalg.lstsq(X2, y, rcond=None)[0]
            e2 = y - X2 @ b2
            se_b = math.sqrt((e2 @ e2) / (n - 3) * np.linalg.inv(X2.T @ X2)[2, 2])

            ab = b1[1] * b2[2]
            se_ab = math.sqrt((b2[2] * se_a) ** 2 + (b1[1] * se_b) ** 2 + (se_a * se_b) ** 2)
            if abs(ab / se_ab) > 1.96:
                rejects += 1
        results.append({"n": n, "power_ab_010": round(rejects / n_sims, 4)})
    return results


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def make_figures(imai_res, ovb_res, cmb_res, power_res):
    plt.rcParams.update({
        "font.sans-serif": ["SimHei", "Microsoft YaHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.dpi": 180,
    })

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.3))

    # Panel A: Imai-Keele-Yamamoto ACME(rho) curve
    ax = axes[0]
    rhos = imai_res["curve"]["rhos"]
    acme = imai_res["curve"]["acme"]
    lo = imai_res["curve"]["lo"]
    hi = imai_res["curve"]["hi"]
    ax.plot(rhos, acme, color="#17324D", lw=2.2, label="Adjusted ACME($\\rho$)")
    ax.fill_between(rhos, lo, hi, color="#0F766E", alpha=0.22, label="95% HC3 CI")
    ax.axhline(0, color="#6B7280", ls="--", lw=1.0)
    ax.axvline(imai_res["rho_star_ols"], color="#DC2626", ls=":", lw=1.5,
               label=f"Breakdown $\\rho^*={imai_res['rho_star_ols']:.3f}$")
    ax.axvline(imai_res["rho_ci95_crosses_zero"], color="#D97706", ls="-.", lw=1.3,
               label=f"CI=0 at $\\rho={imai_res['rho_ci95_crosses_zero']:.3f}$")
    ax.set_title("(a) Mediation Confounding Sensitivity", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Unmeasured Confounding $\\rho = \\mathrm{Corr}(\\varepsilon_2, \\varepsilon_3)$")
    ax.set_ylabel("Indirect Effect $\\mathrm{ACME}(\\rho)$")
    ax.set_ylim(-0.25, 0.55)
    ax.legend(fontsize=8, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: Cinelli-Hazlett OVB Contour for M -> Y | X, C (path b, HC3)
    ax = axes[1]
    t_b = PAPER_STATS["adjusted_ols"]["b"]["t_hc3"]
    df_b = PAPER_STATS["adjusted_ols"]["b"]["df"]
    b_est = PAPER_STATS["adjusted_ols"]["b"]["B"]
    se_b = PAPER_STATS["adjusted_ols"]["b"]["se_hc3"]
    r2_dz = np.linspace(0.001, 0.50, 120)
    r2_yz = np.linspace(0.001, 0.50, 120)
    R_dz, R_yz = np.meshgrid(r2_dz, r2_yz)
    # Adjusted estimate surface: b_adj = b_est - se_b * sqrt(df_b) * sqrt(R_yz * R_dz / (1 - R_dz))
    bias = se_b * math.sqrt(df_b) * np.sqrt((R_yz * R_dz) / (1.0 - R_dz))
    B_adj = b_est - bias
    cs = ax.contour(R_dz, R_yz, B_adj, levels=[0.0, 0.10, 0.20, 0.30], colors=["#DC2626", "#D97706", "#0F766E", "#17324D"], linewidths=[2.0, 1.3, 1.3, 1.3])
    ax.clabel(cs, inline=True, fontsize=8, fmt="%.2f")
    rv = ovb_res["b"]["HC3"]["RV_q1"]
    rv_a = ovb_res["b"]["HC3"]["RV_q1_alpha005"]
    ax.scatter([rv], [rv], color="#DC2626", zorder=5, s=36, label=f"$RV_{{q=1}}={rv*100:.1f}\\%$")
    ax.scatter([rv_a], [rv_a], color="#D97706", zorder=5, s=36, marker="s", label=f"$RV_{{q=1,\\alpha=0.05}}={rv_a*100:.1f}\\%$")
    ax.set_title("(b) OVB Contour for Path $b$ ($M\\to Y\\mid X,C$)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Partial $R^2$ of Confounder with $M$")
    ax.set_ylabel("Partial $R^2$ of Confounder with $Y$")
    ax.legend(fontsize=8, loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Contamination sweep reproducing 0.103 -> 0.185 shift
    ax = axes[2]
    sweep = cmb_res["contamination_sweep"]
    xs = [d["contamination_pct"] for d in sweep]
    ys = [d["ab_mean"] for d in sweep]
    ylo = [d["ab_q05"] for d in sweep]
    yhi = [d["ab_q95"] for d in sweep]
    ax.plot(xs, ys, "-o", color="#17324D", lw=2.2, label="Simulated $\\widehat{ab}$ (EFA-SEM)")
    ax.fill_between(xs, ylo, yhi, color="#0F766E", alpha=0.20, label="90% MC Envelope")
    ax.axhline(0.103, color="#0F766E", ls="--", lw=1.2, label="Paper Strict $n=307$ (0.103)")
    ax.axhline(0.185, color="#DC2626", ls="--", lw=1.2, label="Paper Full $n=380$ (0.185)")
    ax.axvline(19.21, color="#6B7280", ls=":", lw=1.2, label="Observed Flag Rate (19.2%)")
    ax.set_title("(c) Careless-Response Inflation Mechanism", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("Flagged Straight-Lining / Satisficing Rate (%)")
    ax.set_ylabel("Estimated Indirect Effect $\\widehat{ab}$")
    ax.legend(fontsize=7.6, loc="upper left", frameon=True)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig_path = OUT_DIR / "causal_sensitivity_audit.png"
    plt.savefig(fig_path, dpi=200)
    plt.close(fig)
    return str(fig_path)


def main():
    imai_res = imai_mediation_sensitivity()
    ovb_res = run_ovb_audit()
    cmb_res = run_cmb_and_straightline_audit()
    power_res = longitudinal_power_curve()
    fig_path = make_figures(imai_res, ovb_res, cmb_res, power_res)

    # Remove numpy arrays before JSON dump
    imai_summary = {k: v for k, v in imai_res.items() if k != "curve"}
    summary = {
        "imai_2010_mediation_sensitivity": imai_summary,
        "cinelli_hazlett_2020_ovb": ovb_res,
        "reliability_and_cmb_stress_test": cmb_res,
        "longitudinal_power_curve": power_res,
        "figure_path": fig_path,
    }
    json_path = OUT_DIR / "audit_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("=== PROJECT 1 AUDIT COMPLETE ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
