"""Colab 업로드용으로 데이터셋을 줄여서 zip으로 묶는다.

사진 긴 변을 --size(기본 960)로 줄인다. YOLO 라벨은 0~1 비율 좌표라서 그대로 복사한다.
data.yaml의 path는 Colab에서 압축을 풀 위치(/content/dataset)로 바꾼다.

사용 예:
  python scripts/pack_for_colab.py --dataset dataset --out dataset_960.zip
"""
import argparse, os, zipfile

import cv2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset")
    ap.add_argument("--out", default="dataset_960.zip")
    ap.add_argument("--size", type=int, default=960)
    ap.add_argument("--colab-path", default="/content/dataset")
    args = ap.parse_args()

    n = 0
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_STORED) as z:  # jpg는 이미 압축돼 있어서 STORED
        for sp in ["train", "val", "test"]:
            img_dir = os.path.join(args.dataset, "images", sp)
            for f in sorted(os.listdir(img_dir)):
                img = cv2.imread(os.path.join(img_dir, f))
                if img is None:
                    raise SystemExit(f"사진을 읽을 수 없음: {sp}/{f}")
                h, w = img.shape[:2]
                s = args.size / max(h, w)
                if s < 1:
                    img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
                z.writestr(f"dataset/images/{sp}/{f}", buf.tobytes())
                n += 1
            lbl_dir = os.path.join(args.dataset, "labels", sp)
            for f in sorted(os.listdir(lbl_dir)):
                z.write(os.path.join(lbl_dir, f), f"dataset/labels/{sp}/{f}")
        yaml_txt = open(os.path.join(args.dataset, "data.yaml")).read().splitlines()
        yaml_txt = [f"path: {args.colab_path}" if l.startswith("path:") else l for l in yaml_txt]
        z.writestr("dataset/data.yaml", "\n".join(yaml_txt) + "\n")
    print(f"사진 {n}장 -> {args.out} ({os.path.getsize(args.out) / 1e6:.0f}MB)")


if __name__ == "__main__":
    main()
