import argparse
import csv
import os
import pickle
import sys
import time

import numpy as np
import open_clip
import torch
from PIL import Image

CIRTORCH_ROOT = os.path.expanduser("~/cnnimageretrieval-pytorch")
sys.path.insert(0, CIRTORCH_ROOT)
from cirtorch.utils.evaluate import compute_map


def load_list(path):
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


@torch.no_grad()
def extract_embeddings(model, preprocess, img_paths, device, batch_size=64, bboxes=None):
    model.eval()

    all_embeddings = []
    for i in range(0, len(img_paths), batch_size):
        batch_paths = img_paths[i : i + batch_size]
        imgs = []

        for idx, p in enumerate(batch_paths):
            img = Image.open(p).convert("RGB")

            if bboxes is not None and bboxes[i + idx] is not None:
                # revisitop bbx format: [x1, y1, x2, y2]
                img = img.crop(tuple(bboxes[i + idx]))

            imgs.append(preprocess(img))

        tensor = torch.stack(imgs).to(device)
        feats = model.encode_image(tensor)
        feats = feats / feats.norm(dim=-1, keepdim=True)
        all_embeddings.append(feats.cpu().numpy().astype(np.float32))

    return np.vstack(all_embeddings)


def main():
    parser = argparse.ArgumentParser(description="CLIP Baseline Evaluation")
    parser.add_argument("--dataset", type=str, default="roxford5k", choices=["roxford5k", "rparis6k"])
    parser.add_argument("--model", type=str, default="ViT-B-16")
    parser.add_argument("--pretrained", type=str, default="openai")
    parser.add_argument("--features-dir", type=str, default="data/features")
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out-csv", type=str, default="results/clip_baseline.csv")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    feat_dir = os.path.join(args.features_dir, args.dataset)
    img_dir = os.path.join(args.data_root, args.dataset, "jpg")
    gnd_path = os.path.join(args.data_root, args.dataset, f"gnd_{args.dataset}.pkl")

    with open(gnd_path, "rb") as f:
        cfg = pickle.load(f)

    gnd = cfg["gnd"]
    bboxes = [g.get("bbx", None) for g in gnd]

    # Resolve image paths from images.txt / queries.txt (fallback to gnd list)
    imlist = (
        load_list(os.path.join(feat_dir, "images.txt"))
        if os.path.exists(os.path.join(feat_dir, "images.txt"))
        else cfg["imlist"]
    )
    qimlist = (
        load_list(os.path.join(feat_dir, "queries.txt"))
        if os.path.exists(os.path.join(feat_dir, "queries.txt"))
        else cfg["qimlist"]
    )

    db_paths = [
        p if os.path.isabs(p) else os.path.join(img_dir, p if p.endswith(".jpg") else f"{p}.jpg") for p in imlist
    ]
    q_paths = [
        p if os.path.isabs(p) else os.path.join(img_dir, p if p.endswith(".jpg") else f"{p}.jpg") for p in qimlist
    ]

    print(f"Loading CLIP {args.model} ({args.pretrained}) on {device}")
    model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=args.pretrained, device=device)

    t0 = time.perf_counter()
    db_clip = extract_embeddings(model, preprocess, db_paths, device, args.batch_size)
    q_clip = extract_embeddings(model, preprocess, q_paths, device, args.batch_size, bboxes=bboxes)
    t_extract = time.perf_counter() - t0

    # Save features in shared project format
    np.save(os.path.join(feat_dir, "db_clip.npy"), db_clip)
    np.save(os.path.join(feat_dir, "q_clip.npy"), q_clip)

    # Exact cosine similarity search
    t0 = time.perf_counter()
    scores = q_clip @ db_clip.T  # (Q, N)
    ranks = np.argsort(-scores, axis=1).astype(np.int32)  # (Q, N)
    t_search_ms = (time.perf_counter() - t0) * 1000 / len(q_paths)

    # Save top 1000 shortlist in shared format
    np.save(os.path.join(feat_dir, "ranks_clip.npy"), ranks[:, :1000])

    # Evaluate
    gnd_med = [{"ok": np.concatenate([g["easy"], g["hard"]]), "junk": g["junk"]} for g in gnd]
    map_med, _, mp_med, _ = compute_map(ranks.T, gnd_med, kappas=[10])

    gnd_hard = [{"ok": g["hard"], "junk": np.concatenate([g["junk"], g["easy"]])} for g in gnd]
    map_hard, _, mp_hard, _ = compute_map(ranks.T, gnd_hard, kappas=[10])

    row = {
        "dataset": args.dataset,
        "model": f"CLIP_{args.model}_{args.pretrained}",
        "dim": db_clip.shape[1],
        "bytes_per_img": db_clip.shape[1] * 4,
        "extract_time_s": round(t_extract, 2),
        "search_latency_ms": round(t_search_ms, 3),
        "mAP_M": round(map_med * 100, 2),
        "mAP_H": round(map_hard * 100, 2),
        "mP@10_M": round(mp_med[0] * 100, 2),
        "mP@10_H": round(mp_hard[0] * 100, 2),
    }

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    file_exists = os.path.exists(args.out_csv)
    with open(args.out_csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row.keys())
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)

    print("CLIP Results:", row)


if __name__ == "__main__":
    main()
