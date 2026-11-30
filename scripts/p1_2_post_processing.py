"""
p1_2_post_processing.py (수정본)
교수님 높이 보정(create_height_corrected_target) 앞에 좌우 보정, 글리치 제거, 보간, smoothing, 뼈 길이 고정을 추가했다.
"""
import os, sys, glob, subprocess
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d, CubicSpline, PchipInterpolator
from scipy.signal import savgol_filter, butter, filtfilt, medfilt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

RAW_KEYPOINTS_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
OUT_DIR = os.path.join(ROOT, "data", "processed")

LEFT_FOOT, RIGHT_FOOT = 31, 32


def load_raw_keypoints(npz_path):
    """Load BlazePose raw data (T,33,3)."""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame","landmark","x","y","z","visibility"])

    pts_seq = []

    for f, group in df.groupby("frame"):
        group = group.sort_values("landmark")
        pts = group[["x","y","z"]].values  # (33,3)
        pts_seq.append(pts)

    return np.array(pts_seq)   # (T,33,3)


def create_height_corrected_target(raw_seq):
    """
    raw_seq: (T,33,3)
    Return target height corrected (T,33,3)
    """

    seq = raw_seq.copy()

    # BlazePose foot joints
    LEFT_FOOT = 31
    RIGHT_FOOT = 32

    # 모든 프레임에서 발의 y값 중 최소값 → ground level
    foot_y = np.minimum(seq[:, LEFT_FOOT, 1], seq[:, RIGHT_FOOT, 1])
    
    # reshape to (T,1) → broadcast to (T,33)
    frame_ground = foot_y[:, None]

    # 전체 시퀀스를 ground=0으로 맞춤
    seq[:, :, 1] -= frame_ground

    # 땅 아래(-)로 떨어지지 않게 clamp
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)

    return seq

def export_unity_csv(motion, output_path):
    """
    motion: (T, 33, 3)
    Export Unity-compatible CSV.
    """

    T, n_landmarks, _ = motion.shape

    rows = []

    for t in range(T):
        for landmark in range(n_landmarks):

            x, y, z = motion[t, landmark]

            rows.append([
                t,
                landmark,
                float(x),
                float(y),
                float(z),
                1.0
            ])

    df = pd.DataFrame(
        rows,
        columns=[
            "frame",
            "landmark",
            "x",
            "y",
            "z",
            "visibility"
        ]
    )

    # 문자열 경로 처리
    output_path = os.path.abspath(output_path)

    os.makedirs(
        os.path.dirname(output_path),
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print(f"Unity CSV saved: {output_path}")
    print(f"Frames: {T}")
    print(f"Landmarks: {n_landmarks}")
    print(f"Total rows: {len(df)}")


SKELETON_TREE = [
    (11, 13), (13, 15), (15, 17), (15, 19), (15, 21),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22),
    (23, 25), (25, 27), (27, 29), (27, 31),
    (24, 26), (26, 28), (28, 30), (28, 32),
]


def load_raw_keypoints_with_gaps(npz_path, n_video_frames=None):
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"]).astype(float)
    T = int(df.frame.max()) + 1
    if n_video_frames is not None:
        T = max(T, int(n_video_frames))
    pos = np.full((T, 33, 3), np.nan)
    vis = np.zeros((T, 33))
    f = df.frame.astype(int).to_numpy()
    l = df.landmark.astype(int).to_numpy()
    pos[f, l] = df[["x", "y", "z"]].to_numpy()
    vis[f, l] = df.visibility.to_numpy()
    return pos, vis


def video_info(npz_path):
    base = os.path.splitext(os.path.basename(npz_path))[0]
    for d in [RAW_VIDEO_DIR, os.path.dirname(npz_path)]:
        mp4 = os.path.join(d, base + ".mp4")
        if os.path.exists(mp4):
            try:
                import cv2
                cap = cv2.VideoCapture(mp4)
                fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                if fps > 0:
                    return fps, n
            except Exception:
                pass
            try:
                o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                                    "-show_entries", "stream=r_frame_rate,nb_read_packets", "-of", "csv=p=0", mp4],
                                   capture_output=True, text=True).stdout.strip().split(",")
                a, b = o[0].split("/")
                return float(a) / float(b), int(o[1])
            except Exception:
                pass
    info_path = os.path.join(os.path.dirname(npz_path), "video_info.json")
    if os.path.exists(info_path):
        import json, unicodedata
        name = unicodedata.normalize("NFC", base)
        for key, v in json.load(open(info_path, encoding="utf-8")).items():
            if name.startswith(key):
                return float(v["fps"]), int(v["frames"])
    print(f"  [warn] fps를 알 수 없어 30fps로 가정: {base}")
    return 30.0, None


LR_PAIRS = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16), (17, 18),
            (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30), (31, 32)]
LIMBS = {"arm": ([13, 15, 17, 19, 21], [14, 16, 18, 20, 22]),
         "leg": ([25, 27, 29, 31], [26, 28, 30, 32])}


def _swap_all(frame):
    f = frame.copy()
    for a, b in LR_PAIRS:
        f[[a, b]] = f[[b, a]]
    return f


def _torso_dir(f):
    u = (f[11] - f[12]) + (f[23] - f[24])
    return np.array([u[0], u[2]])


def fix_lr_flips(pos, limb_ratio=0.5, limb_min=0.15):
    out = pos.copy()
    valid = np.where(~np.isnan(out[:, 0, 0]))[0]
    parity = np.zeros(len(out), dtype=int)
    p = 0
    for i in range(1, len(valid)):
        t0, t1 = valid[i - 1], valid[i]
        d0, d1 = _torso_dir(pos[t0]), _torso_dir(pos[t1])
        if np.dot(d0, d1) < 0:
            p ^= 1
        parity[t1] = p
    if parity[valid].mean() > 0.5:
        parity[valid] ^= 1
    n_torso_frames = int(parity[valid].sum())
    for t in valid[parity[valid] == 1]:
        out[t] = _swap_all(out[t])
    n_limb = 0
    for i in range(1, len(valid)):
        t, prev = valid[i], out[valid[i - 1]]
        for L, Rr in LIMBS.values():
            keep = np.linalg.norm(out[t, L] - prev[L], axis=1).sum() + np.linalg.norm(out[t, Rr] - prev[Rr], axis=1).sum()
            swap = np.linalg.norm(out[t, L] - prev[Rr], axis=1).sum() + np.linalg.norm(out[t, Rr] - prev[L], axis=1).sum()
            if keep > limb_min * len(L) and swap < limb_ratio * keep:
                tmp = out[t, L].copy(); out[t, L] = out[t, Rr]; out[t, Rr] = tmp
                n_limb += 1
    return out, (n_torso_frames, n_limb)


def detect_glitches(pos, fps, thr=0.08, win_sec=0.1):
    k = max(3, int(round(win_sec * fps)) | 1)
    mask = np.zeros(pos.shape[:2], dtype=bool)
    for j in range(33):
        p = pos[:, j]
        valid = ~np.isnan(p[:, 0])
        if valid.sum() < k:
            continue
        ref = np.stack([medfilt(p[valid, c], k) for c in range(3)], 1)
        dev = np.linalg.norm(p[valid] - ref, axis=1)
        m = np.zeros(len(p), dtype=bool)
        m[np.where(valid)[0]] = dev > thr
        mask[:, j] = m
    return mask


def remove_glitches(pos, fps, thr=0.08, win_sec=0.1):
    out = pos.copy()
    mask = detect_glitches(pos, fps, thr, win_sec)
    out[mask] = np.nan
    return out, mask


def interpolate_gaps(pos, fps, method="pchip", max_gap_sec=0.5):
    out = pos.copy()
    T = len(pos)
    t = np.arange(T)
    max_gap = int(round(max_gap_sec * fps))
    for j in range(33):
        valid = ~np.isnan(pos[:, j, 0])
        if valid.all() or valid.sum() < 4:
            continue
        tv = t[valid]
        for c in range(3):
            yv = pos[valid, j, c]
            if method == "linear":
                f = interp1d(tv, yv, bounds_error=False, fill_value=(yv[0], yv[-1]))
            elif method == "cubic":
                f = CubicSpline(tv, yv, extrapolate=False)
            else:
                f = PchipInterpolator(tv, yv, extrapolate=False)
            filled = f(t)
            out[:, j, c] = np.where(valid, pos[:, j, c], filled)
        miss = np.where(~valid)[0]
        if len(miss):
            runs = np.split(miss, np.where(np.diff(miss) > 1)[0] + 1)
            for r in runs:
                edge = r[0] == 0 or r[-1] == T - 1
                if len(r) > max_gap or edge or np.isnan(out[r, j]).any():
                    src = r[0] - 1 if r[0] > 0 else r[-1] + 1
                    out[r, j] = pos[src, j] if not np.isnan(pos[src, j, 0]) else out[src, j]
    return out


def smooth(pos, fps, method="butter", cutoff_hz=6.0, sg_win_sec=0.2, sg_order=3):
    out = pos.copy()
    if method == "none":
        return out
    if method == "butter":
        wn = min(cutoff_hz / (fps / 2), 0.99)
        b, a = butter(2, wn, btype="low")
        return filtfilt(b, a, pos, axis=0)
    if method == "savgol":
        w = max(sg_order + 2, int(round(sg_win_sec * fps)) | 1)
        return savgol_filter(pos, w, sg_order, axis=0)
    if method == "moving_avg":
        w = max(3, int(round(sg_win_sec * fps)) | 1)
        ker = np.ones(w) / w
        pad = np.pad(pos, ((w // 2, w // 2), (0, 0), (0, 0)), mode="edge")
        return np.apply_along_axis(lambda s: np.convolve(s, ker, "valid"), 0, pad)
    raise ValueError(method)


def enforce_bone_lengths(pos):
    out = pos.copy()
    for a, b in SKELETON_TREE:
        L = np.nanmedian(np.linalg.norm(pos[:, b] - pos[:, a], axis=1))
        d = out[:, b] - out[:, a]
        n = np.linalg.norm(d, axis=1, keepdims=True) + 1e-8
        new_b = out[:, a] + d / n * L
        shift = new_b - out[:, b]
        children = {b}
        for pa, ch in SKELETON_TREE:
            if pa in children:
                children.add(ch)
        for c in children:
            out[:, c] += shift
    return out


DEFAULT_CFG = dict(lr_fix=True, glitch_thr=0.08, glitch_win_sec=0.1,
                   interp="pchip", max_gap_sec=0.5,
                   smooth="butter", cutoff_hz=6.0,
                   bone_fix=True)


def refine_motion(pos, fps, cfg=None, return_mask=False):
    cfg = {**DEFAULT_CFG, **(cfg or {})}
    x = pos
    if cfg["lr_fix"]:
        x, _ = fix_lr_flips(x)
    x, mask = remove_glitches(x, fps, cfg["glitch_thr"], cfg["glitch_win_sec"])
    x = interpolate_gaps(x, fps, cfg["interp"], cfg["max_gap_sec"])
    x = smooth(x, fps, cfg["smooth"], cfg.get("cutoff_hz", 6.0), cfg.get("sg_win_sec", 0.2))
    if cfg["bone_fix"]:
        x = enforce_bone_lengths(x)
    x = create_height_corrected_target(x)
    return (x, mask) if return_mask else x


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(RAW_KEYPOINTS_DIR, "*.npz")))
    print(f"Found {len(paths)} raw keypoint files")
    for path in paths:
        base = os.path.splitext(os.path.basename(path))[0]
        fps, n_frames = video_info(path)
        raw, _ = load_raw_keypoints_with_gaps(path, n_frames)
        n_missing = int(np.isnan(raw[:, 0, 0]).sum())

        provided = create_height_corrected_target(raw[~np.isnan(raw[:, 0, 0])])
        ours, mask = refine_motion(raw, fps, return_mask=True)

        np.save(os.path.join(OUT_DIR, f"{base}_raw.npy"), raw[~np.isnan(raw[:, 0, 0])])
        np.save(os.path.join(OUT_DIR, f"{base}_provided.npy"), provided)
        np.save(os.path.join(OUT_DIR, f"{base}_refined.npy"), ours)
        export_unity_csv(provided, os.path.join(OUT_DIR, f"{base}_provided.csv"))
        export_unity_csv(ours, os.path.join(OUT_DIR, f"{base}_refined.csv"))
        if fps > 45:
            export_unity_csv(ours[::2], os.path.join(OUT_DIR, f"{base}_refined_30fps.csv"))
            export_unity_csv(provided[::2], os.path.join(OUT_DIR, f"{base}_provided_30fps.csv"))
        print(f"  fps={fps:.2f}  missing frames={n_missing}  glitches removed={int(mask.sum())}")


if __name__ == "__main__":
    main()
