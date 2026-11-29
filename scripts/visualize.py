"""변환된 YOLO 라벨을 사진 위에 그려서 눈으로 확인하는 스크립트.

사용 예:
  python scripts/visualize.py --dataset dataset --split train --n 20

결과는 <dataset>/preview/ 에 저장된다. 미착용 클래스가 있는 사진을 먼저 고른다.
"""
import argparse, os, random

import cv2
import yaml

# 착용 = 초록 계열, 미착용 = 빨강 계열 (BGR)
COLORS = {0: (0, 200, 0), 1: (0, 0, 255), 2: (200, 160, 0), 3: (0, 80, 255), 4: (200, 0, 200), 5: (0, 160, 255)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    names = yaml.safe_load(open(os.path.join(args.dataset, "data.yaml")))["names"]
    lbl_dir = os.path.join(args.dataset, "labels", args.split)
    img_dir = os.path.join(args.dataset, "images", args.split)
    out_dir = os.path.join(args.dataset, "preview")
    os.makedirs(out_dir, exist_ok=True)

    files = sorted(os.listdir(lbl_dir))
    random.seed(args.seed)
    random.shuffle(files)
    # 미착용(홀수 id) 박스가 있는 사진을 앞으로
    def has_violation(f):
        return any(int(l.split()[0]) % 2 == 1 for l in open(os.path.join(lbl_dir, f)) if l.strip())
    files.sort(key=lambda f: not has_violation(f))

    for f in files[: args.n]:
        stem = os.path.splitext(f)[0]
        img = cv2.imread(os.path.join(img_dir, stem + ".jpg"))
        if img is None:
            print("사진 없음:", stem); continue
        H, W = img.shape[:2]
        for line in open(os.path.join(lbl_dir, f)):
            if not line.strip():
                continue
            c, cx, cy, w, h = line.split()
            c = int(c); cx, cy, w, h = float(cx) * W, float(cy) * H, float(w) * W, float(h) * H
            x1, y1, x2, y2 = int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)
            col = COLORS.get(c, (255, 255, 255))
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            cv2.putText(img, names[c], (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        cv2.imwrite(os.path.join(out_dir, stem + ".jpg"), cv2.resize(img, (1280, 720)))
    print(f"{min(args.n, len(files))}장 저장 -> {out_dir}")


if __name__ == "__main__":
    main()
