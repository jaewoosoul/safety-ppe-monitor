"""사람이 검수한 test 라벨로 다시 채점하는 스크립트.

원본 라벨은 고치지 않고 data/review/test_reviewed/ 에 세 가지 정답을 따로 만든다.
  A: 원래 test 전체
  B: 애매한 박스가 있는 사진을 뺀 test, 원래 정답
  C: B와 같은 사진, 검수로 고친 정답 (안전모를 쓴 no_helmet -> helmet)
B와 C는 사진이 같으므로 차이는 정답지 때문이다.
사진은 학습 때와 같은 dataset_960.zip의 것을 쓴다.

사용 예:
  python training/evaluate_reviewed.py --weights best.pt --device mps
"""
import argparse, csv, os, shutil, zipfile

import yaml

REVIEW = "data/review/test_no_helmet"
OUT = "data/review/test_reviewed"
ANSWERS = {"worn", "not_worn", "ambiguous"}


def build(zip_path):
    with open(f"{REVIEW}/index.csv", encoding="utf-8") as f:
        idx = {r["no"]: (r["stem"], int(r["line_index"])) for r in csv.DictReader(f)}
    with open(f"{REVIEW}/answers.csv", encoding="utf-8") as f:
        ans = {r["no"]: r["answer"] for r in csv.DictReader(f)}
    assert set(idx) == set(ans) and set(ans.values()) <= ANSWERS, "검수 답이 빠졌거나 잘못됨"

    worn = {idx[n] for n, a in ans.items() if a == "worn"}
    drop = {idx[n][0] for n, a in ans.items() if a == "ambiguous"}
    shutil.rmtree(OUT, ignore_errors=True)
    changed = 0
    with zipfile.ZipFile(zip_path) as z:
        names = yaml.safe_load(z.read("dataset/data.yaml"))["names"]
        imgs = [n for n in z.namelist() if n.startswith("dataset/images/test/") and n.endswith(".jpg")]
        for v in "ABC":
            for d in ("images", "labels"):
                os.makedirs(f"{OUT}/{v}/{d}/test")
        for n in imgs:
            stem = os.path.splitext(os.path.basename(n))[0]
            img = z.read(n)
            lines = z.read(f"dataset/labels/test/{stem}.txt").decode().splitlines()
            for v in "ABC":
                if v != "A" and stem in drop:
                    continue
                out = list(lines)
                if v == "C":
                    for i, l in enumerate(lines):
                        if (stem, i) in worn:
                            c, rest = l.split(maxsplit=1)
                            assert c == "1", f"no_helmet이 아닌 줄: {stem}:{i}"
                            out[i] = "0 " + rest
                            changed += 1
                with open(f"{OUT}/{v}/images/test/{stem}.jpg", "wb") as f:
                    f.write(img)
                with open(f"{OUT}/{v}/labels/test/{stem}.txt", "w", encoding="utf-8") as f:
                    f.write("\n".join(out) + "\n")
    for v in "ABC":
        with open(f"{OUT}/{v}/data.yaml", "w", encoding="utf-8") as f:
            yaml.safe_dump({"path": os.path.abspath(f"{OUT}/{v}"), "train": "images/test",
                            "val": "images/test", "test": "images/test", "names": names}, f)
    skipped = sum(s in drop for s, _ in worn)
    print(f"고친 박스 {changed}개 (애매한 사진에 있어 빠진 '씀' {skipped}개), 뺀 사진 {len(drop)}장")
    assert changed + skipped == len(worn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--zip", default="dataset_960.zip")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--only-build", action="store_true", help="정답지만 만들고 채점은 하지 않음")
    args = ap.parse_args()

    build(args.zip)
    if args.only_build:
        return
    from ultralytics import YOLO
    rows = []
    for v in "ABC":
        m = YOLO(args.weights).val(data=f"{OUT}/{v}/data.yaml", split="test", imgsz=args.imgsz,
                                   device=args.device, plots=False, verbose=False,
                                   project=os.path.abspath("runs/reviewed"), name=v, exist_ok=True)
        rows.append([v, "all", m.box.mp, m.box.mr, m.box.map50, m.box.map])
        for i, c in enumerate(m.box.ap_class_index):
            rows.append([v, m.names[int(c)], *m.box.class_result(i)])
    print("\n정답  클래스        P      R   mAP50  mAP50-95")
    for v, n, *x in rows:
        print(f"{v:4s} {n:10s}", *(f"{k:6.3f}" for k in x))
    with open(f"{OUT}/result.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["labels", "class", "P", "R", "mAP50", "mAP50_95"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
