import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_2_post_processing as R
import p1_4_experiments as E

for f in ["AppleGothic", "Malgun Gothic", "Noto Sans CJK KR", "NanumGothic", "Noto Sans CJK JP"]:
    if any(f == x.name for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

RES = E.RES
RED, BLUE, GRAY, ORANGE = "#d62728", "#1f6fb4", "#999999", "#f0a020"


def main():
    vids = {v["name"]: v for v in E.load_all()}
    dC = pd.read_pickle(f"{RES}/_C.pkl")
    dD = pd.read_pickle(f"{RES}/_D.pkl")

    ry = vids["Ryujin"]
    raw, fps = ry["raw"], ry["fps"]
    t = np.arange(len(raw)) / fps
    provided = R.create_height_corrected_target(raw)
    ours = np.load(f"{RES}/Ryujin_ours.npy")

    sl = slice(int(15.5 * fps), int(18.5 * fps))
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    ax.plot(t[sl], provided[sl, 16, 1], c=RED, lw=1.2, label="원본 (교수님 높이 보정 후)")
    ax.set_xlabel("시간 (초)"); ax.set_ylabel("오른 손목 높이 (m)")
    ax.legend(frameon=False, fontsize=8, loc="lower left"); plt.tight_layout()
    plt.savefig(f"{RES}/fig1_wrist_raw.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    ax.plot(t[sl], provided[sl, 16, 1], c=RED, lw=1.2, label="교수님 방식 (원본 + 높이 보정)")
    ax.plot(t[sl], ours[sl, 16, 1], c=BLUE, lw=2, label="보정 후")
    ax.set_xlabel("시간 (초)"); ax.set_ylabel("오른 손목 높이 (m)")
    ax.legend(frameon=False, fontsize=8, loc="lower left"); plt.tight_layout()
    plt.savefig(f"{RES}/fig4_wrist_traj.png", dpi=150); plt.close()

    sl = slice(int(4 * fps), int(9 * fps))
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    ax.plot(t[sl], provided[sl][:, [23, 24], 1].mean(1), c=RED, lw=1.1, label="교수님 방식")
    ax.plot(t[sl], ours[sl][:, [23, 24], 1].mean(1), c=BLUE, lw=2, label="보정 후")
    ax.set_xlabel("시간 (초)"); ax.set_ylabel("골반 높이 (m)")
    ax.legend(frameon=False, fontsize=8); plt.tight_layout()
    plt.savefig(f"{RES}/fig3_pelvis_bounce.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for m, c, lb in [("linear", GRAY, "선형"), ("cubic", ORANGE, "3차 스플라인"), ("pchip", BLUE, "PCHIP")]:
        g = dC[dC.method == m].groupby("gap_sec").err_cm
        ax.errorbar(g.mean().index, g.mean().values, yerr=g.std().values, marker="o", c=c, label=lb, capsize=3, lw=2)
    ax.set_xlabel("빈 구간 길이 (초)"); ax.set_ylabel("복원 오차 (cm)")
    ax.legend(frameon=False, fontsize=9); plt.tight_layout()
    plt.savefig(f"{RES}/fig3_interp.png", dpi=150); plt.close()

    fig, ax = plt.subplots(figsize=(4.4, 3.0))
    g = dD.groupby(["method", "param"])[["jitter", "dev_cm"]].mean().reset_index()
    for m, c, lab in [("butter", BLUE, "버터워스 (Hz)"), ("savgol", ORANGE, "사비츠키-골레이 (초)"), ("moving_avg", GRAY, "이동 평균 (초)")]:
        s = g[g.method == m].sort_values("dev_cm")
        ax.plot(s.dev_cm, s.jitter, "-o", c=c, label=lab, ms=4, lw=2)
        if m == "butter":
            for _, r in s.iterrows():
                ax.annotate(f"{r.param:g}", (r.dev_cm, r.jitter), textcoords="offset points", xytext=(4, 3), fontsize=7, color=c)
    sel = g[(g.method == "butter") & (g.param == 6)].iloc[0]
    ax.scatter(sel.dev_cm, sel.jitter, s=160, facecolors="none", edgecolors=RED, lw=2, zorder=5)
    ax.set_title(f"원본 떨림 = {g[g.method == 'none'].iloc[0].jitter:.0f} m/s²", fontsize=9)
    ax.set_xlabel("원본과의 차이 (cm)  ← 원본에 충실"); ax.set_ylabel("떨림 (m/s²)  ← 부드러움")
    ax.legend(frameon=False, fontsize=8); plt.tight_layout()
    plt.savefig(f"{RES}/fig3_smooth_tradeoff.png", dpi=150); plt.close()
    print("figures done")


if __name__ == "__main__":
    main()
