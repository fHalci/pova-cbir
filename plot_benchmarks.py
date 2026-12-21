import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CSV_PATH = "results/benchmark_summary.csv"
OUT_DIR = "results"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

# RAM vs mAP (Medium)
fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=False)
colors = {
    "ITQ": "#16a34a",
    "PCA-SIGN": "#2563eb",
    "LSH": "#ea580c",
    "FAISS": "#7c3aed",
    "Exact_GeM": "#111827",
    "CLIP": "#dc2626",
}

for ax, ds, title in zip(axes, ["rparis6k", "roxford5k"], ["RParis6k (Base)", "ROxford5k (Base)"]):
    sub = df[df["dataset"] == ds]

    for family in ["ITQ", "PCA-SIGN", "LSH"]:
        s = sub[(sub["pipeline"] == "Custom_2Stage") & (sub["method"].str.startswith(family))].sort_values("ram_bytes")
        ax.plot(
            s["ram_bytes"],
            s["mAP_M"],
            marker="o",
            linewidth=2.2,
            markersize=7,
            color=colors[family],
            label=f"{family} + RANSAC",
        )

    f = sub[sub["pipeline"] == "FAISS"].sort_values("ram_bytes")
    ax.plot(
        f["ram_bytes"],
        f["mAP_M"],
        marker="s",
        linewidth=2.2,
        markersize=7,
        color=colors["FAISS"],
        label="FAISS IVF-PQ + GeM",
    )

    eg = sub[sub["method"] == "Exact_GeM"].iloc[0]
    ax.scatter(
        [eg["ram_bytes"]],
        [eg["mAP_M"]],
        s=130,
        marker="*",
        color=colors["Exact_GeM"],
        zorder=5,
        label="Exact GeM (8192 B)",
    )
    ax.axhline(eg["mAP_M"], color=colors["Exact_GeM"], linestyle="--", linewidth=1, alpha=0.5)

    cl = sub[sub["method"] == "CLIP_ViT-B-16"].iloc[0]
    ax.scatter(
        [cl["ram_bytes"]],
        [cl["mAP_M"]],
        s=110,
        marker="D",
        color=colors["CLIP"],
        zorder=5,
        label="CLIP ViT-B/16 (2048 B)",
    )

    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 16, 32, 2048, 8192])
    ax.set_xticklabels(["8 B\n(64b)", "16 B\n(128b)", "32 B\n(256b)", "2 KB\n(CLIP)", "8 KB\n(GeM)"])
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Index Memory per Image (log scale)")
    ax.set_ylabel("mAP Medium (%)")
    ax.legend(fontsize=8.5, loc="lower right")

fig.suptitle("Compression vs. Retrieval Accuracy (mAP Medium)", fontsize=13, fontweight="bold", y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "ram_vs_map.png"), dpi=180, bbox_inches="tight")
plt.close()

# Stage 2 (RANSAC) impact on mP@10
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
methods = [
    "LSH_64b",
    "LSH_128b",
    "LSH_256b",
    "PCA-SIGN_64b",
    "PCA-SIGN_128b",
    "PCA-SIGN_256b",
    "ITQ_64b",
    "ITQ_128b",
    "ITQ_256b",
]
for ax, ds, title in zip(
    axes,
    ["rparis6k", "roxford5k"],
    ["RParis6k: Stage 1 vs Stage 2 (mP@10 Medium)", "ROxford5k: Stage 1 vs Stage 2 (mP@10 Medium)"],
):
    sub = df[df["dataset"] == ds]
    s1_vals = [sub[sub["method"] == f"{m}+GeM"]["mP@10_M"].values[0] for m in methods]
    s2_vals = [sub[sub["method"] == f"{m}+GeM+RANSAC"]["mP@10_M"].values[0] for m in methods]

    x = np.arange(len(methods))
    w = 0.37
    ax.bar(x - w / 2, s1_vals, w, label="Stage 1 (Hash + GeM)", color="#94a3b8")
    ax.bar(x + w / 2, s2_vals, w, label="Stage 2 (+ RANSAC)", color="#16a34a")

    eg_mp10 = sub[sub["method"] == "Exact_GeM"]["mP@10_M"].values[0]
    ax.axhline(eg_mp10, color="#111827", linestyle="--", linewidth=1.3, label=f"Exact GeM ({eg_mp10:.2f}%)")

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("PCA-SIGN", "PCA") for m in methods], rotation=35, ha="right")
    ax.set_ylabel("mP@10 Medium (%)")
    ax.set_title(title, fontweight="bold")
    ax.set_ylim(97 if ds == "rparis6k" else 78, 100 if ds == "rparis6k" else 89.5)
    ax.legend(fontsize=8.5, loc="lower right")

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "stage2_mp10_boost.png"), dpi=180, bbox_inches="tight")
plt.close()

# Distractor Robustness (+10k R1M mAP)
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
targets = [
    ("Exact_GeM", "Exact GeM"),
    ("IVFPQ_128b+GeM", "FAISS 128b"),
    ("ITQ_256b+GeM+RANSAC", "ITQ 256b+S2"),
    ("ITQ_128b+GeM+RANSAC", "ITQ 128b+S2"),
    ("PCA-SIGN_128b+GeM+RANSAC", "PCA 128b+S2"),
    ("LSH_128b+GeM+RANSAC", "LSH 128b+S2"),
    ("LSH_64b+GeM+RANSAC", "LSH 64b+S2"),
]

for ax, base_ds, title in zip(
    axes,
    ["rparis6k", "roxford5k"],
    ["RParis6k: Base vs +10k R1M (mAP Medium)", "ROxford5k: Base vs +10k R1M (mAP Medium)"],
):
    b_vals = [df[(df["dataset"] == base_ds) & (df["method"] == m)]["mAP_M"].values[0] for m, _ in targets]
    d_vals = [df[(df["dataset"] == f"{base_ds}+10k") & (df["method"] == m)]["mAP_M"].values[0] for m, _ in targets]
    labels = [lbl for _, lbl in targets]

    x = np.arange(len(labels))
    w = 0.37
    ax.bar(x - w / 2, b_vals, w, label="Base Dataset", color="#2563eb")
    ax.bar(x + w / 2, d_vals, w, label="+10k R1M Distractors", color="#f97316")

    for i, (bv, dv) in enumerate(zip(b_vals, d_vals)):
        ax.text(i, max(bv, dv) + 1.0, f"{dv - bv:+.1f}", ha="center", fontsize=8.5, fontweight="bold", color="#b91c1c")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=28, ha="right")
    ax.set_ylabel("mAP Medium (%)")
    ax.set_title(title, fontweight="bold")
    ax.set_ylim(0, 88 if base_ds == "rparis6k" else 75)
    ax.legend(fontsize=8.5)

plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "distractor_robustness.png"), dpi=180, bbox_inches="tight")
plt.close()

print("Saved graphs to", OUT_DIR)
