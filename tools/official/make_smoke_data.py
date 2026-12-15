import argparse
import csv
import hashlib
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser(description=(
        "Build a tiny copy of a processed dataset for an end-to-end smoke run: the first N users with at least "
        "--min_len items, their items remapped to sids 1..M in order of first appearance, and copies of their images."))
    ap.add_argument("--src_dir", required=True, help="processed folder with <name>.txt, _item_meta.csv, _image_pool/")
    ap.add_argument("--src_name", default="Beauty")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--out_name", default="BeautySmoke")
    ap.add_argument("--n_users", type=int, default=48)
    ap.add_argument("--min_len", type=int, default=5)
    args = ap.parse_args()

    users = []
    with open(os.path.join(args.src_dir, f"{args.src_name}.txt"), encoding="utf-8") as f:
        for line in f:
            parts = line.split()
            if len(parts) - 1 >= args.min_len:
                users.append(parts[1:])
            if len(users) == args.n_users:
                break
    if len(users) < args.n_users:
        raise RuntimeError(f"only {len(users)} users with >= {args.min_len} items")

    remap = {}
    for seq in users:
        for sid in seq:
            remap.setdefault(sid, str(len(remap) + 1))

    with open(os.path.join(args.src_dir, f"{args.src_name}_item_meta.csv"), encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames
        rows = {r["sid"]: r for r in reader}
    missing = [s for s in remap if s not in rows]
    if missing:
        raise RuntimeError(f"{len(missing)} sids missing from item meta, e.g. {missing[:5]}")

    os.makedirs(args.out_dir, exist_ok=True)
    pool_src = os.path.join(args.src_dir, f"{args.src_name}_image_pool")
    pool_dst = os.path.join(args.out_dir, f"{args.out_name}_image_pool")
    os.makedirs(pool_dst, exist_ok=True)
    txt = os.path.join(args.out_dir, f"{args.out_name}.txt")
    with open(txt, "w", encoding="utf-8") as f:
        for uid, seq in enumerate(users, start=1):
            f.write(" ".join([str(uid)] + [remap[s] for s in seq]) + "\n")
    with open(os.path.join(args.out_dir, f"{args.out_name}_item_meta.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for old, new in sorted(remap.items(), key=lambda kv: int(kv[1])):
            w.writerow(dict(rows[old], sid=new))
            shutil.copyfile(os.path.join(pool_src, f"{old}.jpg"), os.path.join(pool_dst, f"{new}.jpg"))
    with open(txt, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()
    report = {"users": len(users), "items": len(remap), "interactions": sum(len(s) for s in users), "sha256_txt": sha}
    print(json.dumps(report))


if __name__ == "__main__":
    main()
