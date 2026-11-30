import os, sys, glob, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p1_2_post_processing as R

ROOT = R.ROOT
RES = os.path.join(ROOT, "results", "motion")
os.makedirs(RES, exist_ok=True)
BODY = list(range(11, 33))
SEEDS = [0, 1, 2]
BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]

NAMES = {"REDRED": "CORTIS", "더블유": "Keonho", "슬기": "Seulgi", "있지_류진": "Ryujin", "있지_채령": "Chaeryeon"}


def short(p):
    import unicodedata
    b = unicodedata.normalize("NFC", os.path.basename(p))
    for k, v in NAMES.items():
        if b.startswith(k):
            return v
    return None


def get_video_info(npz):
    fps, n = R.video_info(npz)
    if False:
        import subprocess
        mp4 = os.path.join(R.RAW_VIDEO_DIR, os.path.basename(npz).replace(".npz", ".mp4"))
        if os.path.exists(mp4):
            o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                                "-show_entries", "stream=r_frame_rate,nb_read_packets", "-of", "csv=p=0", mp4],
                               capture_output=True, text=True).stdout.strip().split(",")
            a, b = o[0].split("/")
            fps, n = float(a) / float(b), int(o[1])
    return fps, n


def drop_nan_frames(x):
    return x[~np.isnan(x[:, 0, 0])]


def jitter(x, fps):
    x = drop_nan_frames(x)[:, BODY]
    return np.linalg.norm(np.diff(x, 2, axis=0), axis=2).mean() * fps ** 2


def glitch_rate(x, thr=0.10):
    x = drop_nan_frames(x)
    mid = (x[:-2] + x[2:]) / 2
    dev = np.linalg.norm(x[1:-1] - mid, axis=2)
    span = np.linalg.norm(x[2:] - x[:-2], axis=2)
    return ((dev > thr) & (span < dev)).any(1).mean() * 100


def bone_cv(x):
    x = drop_nan_frames(x)
    L = np.array([np.linalg.norm(x[:, a] - x[:, b], axis=1) for a, b in BONES])
    return (L.std(1) / L.mean(1)).mean() * 100


def hip_bounce(x, fps):
    x = drop_nan_frames(x)
    h = x[:, [23, 24], 1].mean(1)
    return np.abs(np.diff(h, 2)).mean() * fps ** 2


def lr_flips(x):
    x = drop_nan_frames(x)
    d = np.stack([R._torso_dir(f) for f in x])
    return int(((d[1:] * d[:-1]).sum(1) < 0).sum())


def all_metrics(x, fps):
    return dict(jitter=jitter(x, fps), glitch=glitch_rate(x), lr_flips=lr_flips(x),
                bone_cv=bone_cv(x), hip_bounce=hip_bounce(x, fps))


def summarize(df, cols):
    g = df.groupby("method")[cols]
    return g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)


def load_all():
    out = []
    for p in sorted(glob.glob(os.path.join(R.RAW_KEYPOINTS_DIR, "*.npz"))):
        if short(p) is None:
            print(f"  (건너뜀: 보고서 대상 영상 아님) {os.path.basename(p)}")
            continue
        fps, n = get_video_info(p)
        raw, vis = R.load_raw_keypoints_with_gaps(p, n)
        out.append(dict(name=short(p), path=p, fps=fps, raw=raw, vis=vis))
    return out


def main():
    vids = load_all()
    print("Videos:", [(v["name"], round(v["fps"], 2), len(v["raw"])) for v in vids])

    rows = []
    for v in vids:
        raw = v["raw"]
        rows.append(dict(video=v["name"], fps=round(v["fps"], 2), frames=len(raw),
                         missing=int(np.isnan(raw[:, 0, 0]).sum()),
                         glitch_pct=glitch_rate(raw), bone_cv=bone_cv(raw), jitter=jitter(raw, v["fps"]),
                         foot_vis=v["vis"][:, 27:33].mean(), finger_vis=v["vis"][:, 17:23].mean()))
    pd.DataFrame(rows).round(3).to_csv(f"{RES}/00_data_summary.csv", index=False)
    print(pd.DataFrame(rows).round(2))

    rowsB = []
    for v in vids:
        for thr in [0.04, 0.06, 0.08, 0.12, 0.16]:
            x, m = R.remove_glitches(R.fix_lr_flips(v["raw"])[0], v["fps"], thr)
            x = R.interpolate_gaps(x, v["fps"], "pchip")
            rowsB.append(dict(video=v["name"], thr_cm=thr * 100, removed_pct=m.mean() * 100,
                              glitch_after=glitch_rate(x)))
    dB = pd.DataFrame(rowsB)
    dB.groupby("thr_cm")[["removed_pct", "glitch_after"]].agg(["mean", "std"]).round(3).to_csv(f"{RES}/B_glitch_threshold.csv")
    print("\n[B] glitch threshold\n", dB.groupby("thr_cm")[["removed_pct", "glitch_after"]].mean().round(2))

    rowsB2 = []
    for v in vids:
        fps = v["fps"]
        lr, _ = R.fix_lr_flips(v["raw"])
        clean = R.smooth(R.interpolate_gaps(R.remove_glitches(lr, fps)[0], fps), fps, "butter", cutoff_hz=6)
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            T = len(clean); x = clean.copy(); n = T // 20
            ts = rng.integers(5, T - 5, n); js = rng.choice(BODY, n); amp = rng.uniform(0.1, 0.5, n)
            d = rng.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True)
            x[ts, js] += d * amp[:, None]
            truth = np.zeros((T, 33), bool); truth[ts, js] = True
            for thr in [0.04, 0.06, 0.08, 0.12, 0.16]:
                m = R.detect_glitches(x, fps, thr)
                rowsB2.append(dict(video=v["name"], seed=seed, thr_cm=thr * 100,
                                   recall=(m & truth).sum() / truth.sum() * 100,
                                   false_removal=(m & ~truth).sum() / (~truth).sum() * 100))
    dB2 = pd.DataFrame(rowsB2)
    dB2.groupby("thr_cm")[["recall", "false_removal"]].agg(["mean", "std"]).round(3).to_csv(f"{RES}/B2_glitch_detection.csv")
    print("\n[B2] glitch detection (injected)\n", dB2.groupby("thr_cm")[["recall", "false_removal"]].mean().round(3))

    rowsC = []
    for v in vids:
        fps = v["fps"]
        clean, _ = R.remove_glitches(R.fix_lr_flips(v["raw"])[0], fps)
        clean = R.interpolate_gaps(clean, fps, "pchip")
        T = len(clean)
        for gap_sec in [0.05, 0.15, 0.3, 0.5]:
            L = max(1, int(round(gap_sec * fps)))
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                masked = clean.copy()
                starts = rng.choice(np.arange(5, T - L - 5), size=max(1, T // (L * 10)), replace=False)
                hole = np.zeros(T, bool)
                for s in starts:
                    hole[s:s + L] = True
                masked[hole] = np.nan
                for method in ["linear", "cubic", "pchip"]:
                    rec = R.interpolate_gaps(masked, fps, method, max_gap_sec=1.0)
                    err = np.linalg.norm(rec[hole][:, BODY] - clean[hole][:, BODY], axis=2).mean() * 100
                    rowsC.append(dict(video=v["name"], gap_sec=gap_sec, seed=seed, method=method, err_cm=err))
    dC = pd.DataFrame(rowsC)
    tabC = dC.groupby(["gap_sec", "method"]).err_cm.agg(["mean", "std"]).round(2)
    tabC.to_csv(f"{RES}/C_interpolation.csv")
    print("\n[C] interpolation error (cm)\n", tabC.unstack())

    rowsD = []
    for v in vids:
        fps = v["fps"]
        base, m = R.remove_glitches(R.fix_lr_flips(v["raw"])[0], fps)
        base = R.interpolate_gaps(base, fps, "pchip")
        keep = ~m
        configs = [("none", {})] + \
                  [("butter", dict(cutoff_hz=c)) for c in [2, 3, 4, 6, 8, 10, 12]] + \
                  [("savgol", dict(sg_win_sec=w)) for w in [0.1, 0.2, 0.3, 0.5]] + \
                  [("moving_avg", dict(sg_win_sec=w)) for w in [0.1, 0.2, 0.3]]
        for meth, kw in configs:
            s = R.smooth(base, fps, meth, **kw)
            dev = np.linalg.norm(s - base, axis=2)[:, BODY][keep[:, BODY]].mean() * 100
            label = meth if not kw else f"{meth}_{list(kw.values())[0]}"
            rowsD.append(dict(video=v["name"], method=meth, param=list(kw.values())[0] if kw else 0,
                              label=label, jitter=jitter(s, fps), dev_cm=dev))
    dD = pd.DataFrame(rowsD)
    tabD = dD.groupby(["method", "param"])[["jitter", "dev_cm"]].agg(["mean", "std"]).round(3)
    tabD.to_csv(f"{RES}/D_smoothing.csv")
    print("\n[D] smoothing\n", dD.groupby(["method", "param"])[["jitter", "dev_cm"]].mean().round(2))

    rowsF, rowsE, rowsG = [], [], []
    for v in vids:
        fps, raw = v["fps"], v["raw"]
        nn = drop_nan_frames(raw)
        lr, _ = R.fix_lr_flips(raw)
        g, _ = R.remove_glitches(lr, fps)
        gi = R.interpolate_gaps(g, fps, "pchip")
        gis = R.smooth(gi, fps, "butter", cutoff_hz=6)
        gisb = R.enforce_bone_lengths(gis)
        stages = {
            "0_raw(hip-centered)": nn,
            "1_provided": R.create_height_corrected_target(nn),
            "2_+LRfix": R.create_height_corrected_target(drop_nan_frames(lr)),
            "3_+glitch+interp": R.create_height_corrected_target(gi),
            "4_+smooth": R.create_height_corrected_target(gis),
            "5_+bonefix(ours)": R.create_height_corrected_target(gisb),
            "x_smooth_without_LRfix": R.create_height_corrected_target(
                R.smooth(R.interpolate_gaps(R.remove_glitches(raw, fps)[0], fps), fps, "butter", cutoff_hz=6)),
        }
        for k, x in stages.items():
            rowsF.append(dict(video=v["name"], method=k, **all_metrics(x, fps)))
        np.save(f"{RES}/{v['name']}_ours.npy", stages["5_+bonefix(ours)"])
        np.save(f"{RES}/{v['name']}_provided.npy", stages["1_provided"])

        for name, x in [("height_first_then_smooth", R.smooth(R.create_height_corrected_target(gi), fps, "butter", cutoff_hz=6)),
                        ("smooth_first_then_height", R.create_height_corrected_target(gis))]:
            f = np.minimum(x[:, 31, 1], x[:, 32, 1])
            rowsE.append(dict(video=v["name"], order=name, hip_bounce=hip_bounce(x, fps),
                              foot_float_pct=(f > 0.02).mean() * 100, foot_max_float_cm=f.max() * 100,
                              below_ground_pct=(x[:, :, 1] < -0.01).any(1).mean() * 100))

        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            T = len(gis)
            x = gis.copy()
            n = T // 20
            ts = rng.integers(5, T - 5, n); js = rng.choice(BODY, n)
            dirs = rng.normal(size=(n, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
            x[ts, js] += dirs * 0.3
            near = np.zeros((T, 33), bool)
            w = int(0.1 * fps)
            for t, j in zip(ts, js):
                near[max(0, t - w):t + w + 1, j] = True
            s_only = R.smooth(x, fps, "butter", cutoff_hz=6)
            y = R.smooth(R.interpolate_gaps(R.remove_glitches(x, fps)[0], fps), fps, "butter", cutoff_hz=6)
            for name, o in [("smooth_only", s_only), ("remove+interp+smooth", y)]:
                e = np.linalg.norm(o - gis, axis=2)
                rowsG.append(dict(video=v["name"], seed=seed, method=name,
                                  err_near_cm=e[near].mean() * 100, max_err_cm=e[near].max() * 100))

    dF = pd.DataFrame(rowsF)
    dF.to_csv(f"{RES}/F_ablation_per_video.csv", index=False)
    tabF = summarize(dF, ["jitter", "glitch", "lr_flips", "bone_cv", "hip_bounce"])
    tabF.to_csv(f"{RES}/F_ablation_summary.csv")
    print("\n[F] ablation (mean ± std over 5 videos)\n", tabF.to_string())
    dE = pd.DataFrame(rowsE); dE.to_csv(f"{RES}/E_height_order.csv", index=False)
    print("\n[E] height-correction order\n", dE.groupby("order").mean(numeric_only=True).round(3).to_string())
    dG = pd.DataFrame(rowsG); dG.to_csv(f"{RES}/G_spike_injection.csv", index=False)
    print("\n[G] spike injection\n", dG.groupby("method")[["err_near_cm", "max_err_cm"]].agg(["mean", "std"]).round(2).to_string())

    for k, d in dict(B=dB, B2=dB2, C=dC, D=dD, E=dE, F=dF, G=dG).items():
        d.to_pickle(f"{RES}/_{k}.pkl")


if __name__ == "__main__":
    main()
