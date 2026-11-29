"""AI Hub zip 압축 해제기 (한글 폴더명 깨짐 방지).

AI Hub zip은 파일 이름이 cp949(한국어 윈도우 인코딩)로 저장돼 있어서
Mac 기본 unzip으로 풀면 폴더명이 깨진다. 이 스크립트는 이름을 복원해서 푼다.

사용 예:
  python scripts/extract_zip.py <zip 경로> data/raw/images
"""
import os, sys, zipfile


def fix_name(info):
    # UTF-8 플래그(0x800)가 있으면 이름이 이미 정상이다
    if info.flag_bits & 0x800:
        return info.filename
    try:
        return info.filename.encode("cp437").decode("cp949")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return info.filename


def main(zip_path, out_dir):
    out_dir = os.path.abspath(out_dir)
    done = skipped = 0
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.infolist() if not m.is_dir()]
        for i, m in enumerate(members, 1):
            name = fix_name(m)
            if name.startswith("__MACOSX/") or os.path.basename(name).startswith("._"):
                continue
            dest = os.path.abspath(os.path.join(out_dir, name))
            if not dest.startswith(out_dir + os.sep):  # zip 밖 경로로 쓰는 것 방지
                print("경로 이상, 건너뜀:", name)
                continue
            if os.path.exists(dest) and os.path.getsize(dest) == m.file_size:
                skipped += 1
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            with z.open(m) as src, open(dest, "wb") as dst:
                while chunk := src.read(1 << 20):
                    dst.write(chunk)
            done += 1
            if i % 1000 == 0:
                print(f"{i}/{len(members)}")
    print(f"완료: 새로 푼 파일 {done}개, 이미 있어서 건너뜀 {skipped}개 -> {out_dir}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
