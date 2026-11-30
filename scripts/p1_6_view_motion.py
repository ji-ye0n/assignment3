"""
사용법: python scripts/p1_6_view_motion.py 류진 --start 16.8 --end 17.4 --speed 0.25
주황 = 베이스라인(교수님 높이 보정), 초록 = 보정 후
"""
import os, sys, glob, argparse
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from utils.viser_test import PoseViser
import p1_2_post_processing as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("keyword", help="npz 파일 이름에 들어간 단어 (예: 류진, 슬기, CORTIS)")
    ap.add_argument("--single", action="store_true", help="보정 후 하나만 재생")
    ap.add_argument("--start", type=float, default=0, help="시작 시간(초)")
    ap.add_argument("--end", type=float, default=None, help="끝 시간(초)")
    ap.add_argument("--speed", type=float, default=1.0, help="재생 속도 (0.25 = 4배 느리게)")
    args = ap.parse_args()

    paths = [p for p in glob.glob(os.path.join(R.RAW_KEYPOINTS_DIR, "*.npz")) if args.keyword in os.path.basename(p)]
    if not paths:
        print(f"'{args.keyword}'가 들어간 npz가 없습니다: {R.RAW_KEYPOINTS_DIR}")
        return
    paths.sort(key=lambda p: os.path.basename(p).find(args.keyword))
    if len(paths) > 1:
        print("여러 파일이 맞아서 첫 번째를 재생합니다:", *[" - " + os.path.basename(p) for p in paths], sep="\n")
    path = paths[0]
    fps, n = R.video_info(path)
    print(f"영상: {os.path.basename(path)}  ({fps:.2f} fps)")

    raw, _ = R.load_raw_keypoints_with_gaps(path, n)
    filled = raw.copy()
    for t in range(1, len(filled)):
        if np.isnan(filled[t, 0, 0]):
            filled[t] = filled[t - 1]
    if np.isnan(filled[0, 0, 0]):
        first = np.where(~np.isnan(filled[:, 0, 0]))[0][0]
        filled[:first] = filled[first]
    provided = R.create_height_corrected_target(filled)
    refined = R.refine_motion(raw, fps)

    a = int(args.start * fps)
    b = int(args.end * fps) if args.end else len(raw)
    provided, refined = provided[a:b], refined[a:b]

    vis = PoseViser(fps=fps * args.speed)
    if args.single:
        vis.play_sequence(refined)
    else:
        print("주황색 뼈대 = 교수님 방식(provided),  초록색 뼈대 = 보정 후(refined)  ※ 화면상 좌우는 카메라 방향에 따라 바뀜")
        vis.play_two_sequences(provided, refined, offset=1.5)


if __name__ == "__main__":
    main()
