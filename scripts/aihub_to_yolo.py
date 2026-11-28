"""AI Hub '공사현장 안전장비 인식 이미지' 라벨(JSON) -> YOLO 포맷 변환기.

사용 예:
  python aihub_to_yolo.py --labels ./aihub/labels --images ./aihub/images \
      --out ./dataset --folder-filter 안전보호구만 --max-images 20000

- 라벨 폴더는 재귀로 탐색해요. 폴더 이름이 '#Uc548' 같은 형태로 깨져 있어도 자동으로 복원해요.
- 이미지가 없으면(--images 생략) 라벨과 통계만 만들어요. 어떤 이미지를 받을지 고를 때 써요.
- 폴리곤(안전벨트/안전고리)은 외곽 박스로 바꿔요.
"""
import argparse, collections, json, os, random, re, shutil, sys

# AI Hub 클래스 번호 -> (우리 클래스 id, 이름). 설명서(06. 산업안전 과제 ...pdf) 기준.
CLASS_MAP = {
    "07": (0, "helmet"),          # 안전모 착용
    "08": (1, "no_helmet"),       # 안전모 미착용
    "01": (2, "belt"),            # 안전벨트 착용
    "02": (3, "no_belt"),         # 안전벨트 미착용
    "03": (4, "hook"),            # 안전고리 결착
    "04": (5, "no_hook"),         # 안전고리 미결착
}
OPTIONAL_SHOES = {"05": (6, "shoes"), "06": (7, "no_shoes")}  # --with-shoes 로 포함

def decode_name(s):
    return re.sub(r"#U([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), s)

def to_box(a):
    if "box" in a:
        x1, y1, x2, y2 = a["box"]
    elif "polygon" in a:
        pts = a["polygon"]
        xs = [p[0] for p in pts]; ys = [p[1] for p in pts]
        x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
    else:
        return None
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)

def iter_labels(root, folder_filter):
    for dp, _, files in os.walk(root):
        rel = decode_name(os.path.relpath(dp, root))
        if folder_filter and folder_filter not in rel:
            continue
        for f in files:
            if f.endswith(".json"):
                yield rel, os.path.join(dp, f)

def build_image_index(img_root):
    idx = {}
    for dp, _, files in os.walk(img_root):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                idx[f] = os.path.join(dp, f)
    return idx

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--folder-filter", default="", help="경로에 이 문자열이 있는 폴더만 사용 (예: 안전보호구만)")
    ap.add_argument("--max-images", type=int, default=0, help="0이면 전부")
    ap.add_argument("--min-box", type=int, default=8, help="이보다 작은 박스(px)는 버림")
    ap.add_argument("--with-shoes", action="store_true")
    ap.add_argument("--split", default="0.7,0.2,0.1")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cmap = dict(CLASS_MAP)
    if args.with_shoes:
        cmap.update(OPTIONAL_SHOES)
    names = [n for _, n in sorted(cmap.values())]

    img_idx = build_image_index(args.images) if args.images else None
    stats = collections.Counter()
    samples = []  # (filename, yolo_lines, classes_in_image)
    for rel, path in iter_labels(args.labels, args.folder_filter):
        stats["json_total"] += 1
        try:
            j = json.load(open(path, encoding="utf-8"))
        except Exception:
            stats["json_broken"] += 1; continue
        im = j.get("image", {})
        fn = im.get("filename"); W, H = (im.get("resolution") or [1920, 1080])[:2]
        if img_idx is not None and fn not in img_idx:
            stats["image_missing"] += 1; continue
        lines, cls_set = [], set()
        for a in j.get("annotations", []):
            c = a.get("class")
            if c not in cmap:
                continue
            b = to_box(a)
            if not b:
                continue
            x1, y1, x2, y2 = max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3])
            if x2 - x1 < args.min_box or y2 - y1 < args.min_box:
                stats["box_too_small"] += 1; continue
            cid = cmap[c][0]
            lines.append(f"{cid} {(x1+x2)/2/W:.6f} {(y1+y2)/2/H:.6f} {(x2-x1)/W:.6f} {(y2-y1)/H:.6f}")
            cls_set.add(cid)
        if not lines:
            stats["no_target_class"] += 1; continue
        samples.append((fn, lines, cls_set))

    # 중복 파일명 제거 (같은 이미지가 여러 폴더에 있는 경우)
    seen, uniq = set(), []
    for s in samples:
        if s[0] in seen:
            stats["duplicate"] += 1; continue
        seen.add(s[0]); uniq.append(s)
    samples = uniq

    random.seed(args.seed)
    if args.max_images and len(samples) > args.max_images:
        # 희귀 클래스(미착용 등)가 있는 이미지를 우선 보존
        counts = collections.Counter(c for s in samples for c in s[2])
        rare = {c for c, n in counts.items() if n < len(samples) * 0.15}
        pri = [s for s in samples if s[2] & rare]; rest = [s for s in samples if not (s[2] & rare)]
        random.shuffle(pri); random.shuffle(rest)
        samples = (pri + rest)[: args.max_images]
    random.shuffle(samples)

    r = [float(x) for x in args.split.split(",")]
    n = len(samples); n_tr = int(n * r[0]); n_va = int(n * r[1])
    splits = {"train": samples[:n_tr], "val": samples[n_tr:n_tr + n_va], "test": samples[n_tr + n_va:]}

    table = collections.defaultdict(collections.Counter)
    for sp, items in splits.items():
        os.makedirs(os.path.join(args.out, "labels", sp), exist_ok=True)
        os.makedirs(os.path.join(args.out, "images", sp), exist_ok=True)
        for fn, lines, _ in items:
            stem = os.path.splitext(fn)[0]
            with open(os.path.join(args.out, "labels", sp, stem + ".txt"), "w") as f:
                f.write("\n".join(lines) + "\n")
            for l in lines:
                table[sp][int(l.split()[0])] += 1
            if img_idx is not None:
                shutil.copy2(img_idx[fn], os.path.join(args.out, "images", sp, fn))
        stats[f"images_{sp}"] = len(items)

    with open(os.path.join(args.out, "data.yaml"), "w") as f:
        f.write(f"path: {os.path.abspath(args.out)}\ntrain: images/train\nval: images/val\ntest: images/test\n")
        f.write("names:\n" + "".join(f"  {i}: {nm}\n" for i, nm in enumerate(names)))
    with open(os.path.join(args.out, "file_list.txt"), "w") as f:
        for sp, items in splits.items():
            for fn, _, _ in items:
                f.write(f"{sp}\t{fn}\n")

    rep = ["# 데이터셋 통계", "", "## 처리 결과", ""] + [f"- {k}: {v:,}" for k, v in sorted(stats.items())]
    rep += ["", "## 클래스별 박스 수", "", "| id | class | train | val | test |", "|---|---|---|---|---|"]
    for i, nm in enumerate(names):
        rep.append(f"| {i} | {nm} | {table['train'][i]:,} | {table['val'][i]:,} | {table['test'][i]:,} |")
    open(os.path.join(args.out, "STATS.md"), "w").write("\n".join(rep) + "\n")
    print("\n".join(rep))

if __name__ == "__main__":
    main()
