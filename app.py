import argparse
import glob
import os
import pickle
import sys
import time

import faiss
import gradio as gr
import numpy as np
from PIL import Image, ImageDraw

CIRTORCH_ROOT = os.path.expanduser("~/cnnimageretrieval-pytorch")
sys.path.insert(0, CIRTORCH_ROOT)

try:
    from hashing import encode as hash_encode

    HAS_HASHING = True
except ImportError:
    HAS_HASHING = False

POPCNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def load_list(path):
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def l2_normalize(x, axis=-1, eps=1e-12):
    return x / np.maximum(np.linalg.norm(x, axis=axis, keepdims=True), eps)


def encode_itq_npz(X, model_path):
    """Encodes float32 GeM vectors using saved .npz ITQ/PCA-sign/LSH model."""
    with np.load(model_path, allow_pickle=True) as m:
        if HAS_HASHING:
            try:
                return hash_encode(X, m)
            except Exception:
                pass

        # Extract float arrays directly (ignoring string metadata keys)
        mu = m["mu"].astype(np.float32) if "mu" in m else np.zeros((1, X.shape[1]), dtype=np.float32)
        P = m["P"].astype(np.float32)
        return np.packbits(((X - mu) @ P) > 0, axis=1)


def resolve_paths(base_dir, txt_path, fallback_names=None):
    if os.path.exists(txt_path):
        names = load_list(txt_path)
    elif fallback_names is not None:
        names = fallback_names
    else:
        names = sorted(
            os.path.basename(p)
            for p in glob.glob(os.path.join(base_dir, "*"))
            if p.lower().endswith((".jpg", ".jpeg", ".png", ".webp"))
        )
    return [
        p if os.path.isabs(p) else os.path.join(base_dir, p if os.path.splitext(p)[1] else f"{p}.jpg") for p in names
    ]


class RetrievalBackend:
    def __init__(self, image_db, distractor_db, features_dir, models_dir, dataset, data_root):
        self.image_db = image_db
        self.distractor_db = distractor_db
        self.features_dir = features_dir
        self.models_dir = models_dir
        self.dataset = dataset
        self.feat_dir = os.path.join(features_dir, dataset)

        # Load ground truth pkl
        gnd_path = os.path.join(data_root, dataset, f"gnd_{dataset}.pkl")
        if not os.path.exists(gnd_path):
            gnd_path = os.path.join(data_root, "test", dataset, f"gnd_{dataset}.pkl")

        cfg = None
        if os.path.exists(gnd_path):
            with open(gnd_path, "rb") as f:
                cfg = pickle.load(f)
            self.gnd = cfg["gnd"]
        else:
            self.gnd = None

        self.db_paths = resolve_paths(
            image_db, os.path.join(self.feat_dir, "images.txt"), cfg["imlist"] if cfg else None
        )
        self.q_paths = resolve_paths(
            image_db, os.path.join(self.feat_dir, "queries.txt"), cfg["qimlist"] if cfg else None
        )

        # Core GeM descriptors
        self.db_gem = np.load(os.path.join(self.feat_dir, "db_gem.npy")).astype(np.float32)
        self.q_gem = np.load(os.path.join(self.feat_dir, "q_gem.npy")).astype(np.float32)

        # CLIP features
        db_clip_p = os.path.join(self.feat_dir, "db_clip.npy")
        q_clip_p = os.path.join(self.feat_dir, "q_clip.npy")
        self.has_clip = os.path.exists(db_clip_p) and os.path.exists(q_clip_p)
        if self.has_clip:
            self.db_clip = np.load(db_clip_p).astype(np.float32)
            self.q_clip = np.load(q_clip_p).astype(np.float32)

        # Cross-trained ITQ 128-bit binary codes and model
        cross_ds = "roxford5k" if dataset == "rparis6k" else "rparis6k"
        self.itq_model_path = os.path.join(models_dir, f"itq_128_train-{cross_ds}.npz")
        codes_p = os.path.join(self.feat_dir, "codes_itq_128_train-cross.npy")

        if os.path.exists(codes_p):
            self.db_codes = np.load(codes_p)
        else:
            self.db_codes = encode_itq_npz(self.db_gem, self.itq_model_path)

        if os.path.exists(self.itq_model_path):
            self.q_codes = encode_itq_npz(self.q_gem, self.itq_model_path)
        else:
            rng = np.random.default_rng(42)
            proj = rng.standard_normal((self.db_gem.shape[1], 128), dtype=np.float32)
            self.db_codes = np.packbits((self.db_gem @ proj) > 0, axis=1)
            self.q_codes = np.packbits((self.q_gem @ proj) > 0, axis=1)

        # Stage 2 precomputed RANSAC ranks & inliers
        self.s2_ranks = None
        self.s2_inliers = None
        for r_name, i_name in [
            ("ranks_stage2_stage1_itq128_k100.npy", "inliers_stage2_stage1_itq128_k100.npy"),
            ("ranks_stage2_exact_k100.npy", "inliers_stage2_exact_k100.npy"),
        ]:
            rp, ip = os.path.join(self.feat_dir, r_name), os.path.join(self.feat_dir, i_name)
            if os.path.exists(rp) and os.path.exists(ip):
                self.s2_ranks = np.load(rp)
                self.s2_inliers = np.load(ip)
                break

        # Optional R1M 10k distractors support
        r1m_dir = os.path.join(features_dir, "r1m_10k")
        self.has_r1m = os.path.exists(os.path.join(r1m_dir, "db_gem.npy"))
        if self.has_r1m:
            self.r1m_gem = np.load(os.path.join(r1m_dir, "db_gem.npy")).astype(np.float32)
            r1m_codes_p = os.path.join(r1m_dir, "codes_itq_128_train-cross.npy")
            self.r1m_codes = (
                np.load(r1m_codes_p)
                if os.path.exists(r1m_codes_p)
                else encode_itq_npz(self.r1m_gem, self.itq_model_path)
            )
            r1m_clip_p = os.path.join(r1m_dir, "db_clip.npy")
            self.r1m_clip = np.load(r1m_clip_p).astype(np.float32) if os.path.exists(r1m_clip_p) else None

            dist_base = distractor_db if distractor_db else os.path.join(data_root, "r1m_10k", "jpg")
            self.r1m_paths = resolve_paths(dist_base, os.path.join(r1m_dir, "images.txt"))

            s2_r1m_r = os.path.join(self.feat_dir, "ranks_stage2_exact_r1m_10k_k100.npy")
            s2_r1m_i = os.path.join(self.feat_dir, "inliers_stage2_exact_r1m_10k_k100.npy")
            self.s2_r1m_ranks = np.load(s2_r1m_r) if os.path.exists(s2_r1m_r) else None
            self.s2_r1m_inliers = np.load(s2_r1m_i) if os.path.exists(s2_r1m_i) else None

        # Build FAISS IVF-PQ indices (base and +10k r1m)
        self.faiss_base = self._build_faiss(self.db_gem)
        self.faiss_r1m = self._build_faiss(np.vstack([self.db_gem, self.r1m_gem])) if self.has_r1m else None

    def _build_faiss(self, db_vecs):
        N, D = db_vecs.shape
        nlist = min(256, max(32, int(np.sqrt(N))))

        quantizer = faiss.IndexFlatIP(D)
        pq = faiss.IndexIVFPQ(quantizer, D, nlist, 16, 8, faiss.METRIC_INNER_PRODUCT)

        pq.train(db_vecs)
        pq.add(db_vecs)
        pq.nprobe = 10

        return pq


def get_query_preview(backend, query_idx):
    query_idx = int(query_idx)
    q_path = backend.q_paths[query_idx]
    img = Image.open(q_path).convert("RGB")
    full_img = img.copy()

    if backend.gnd is not None and backend.gnd[query_idx].get("bbx") is not None:
        bbx = tuple(backend.gnd[query_idx]["bbx"])
        draw = ImageDraw.Draw(full_img)
        draw.rectangle(bbx, outline="#22c55e", width=5)
        crop_img = img.crop(bbx)
    else:
        crop_img = img

    label = f"### Selected Query #{query_idx}: `{os.path.basename(q_path)}`"
    return full_img, crop_img, label


def search_topk(backend, query_idx, method, use_r1m, top_k, k1, k2, min_inliers, use_aqe, alpha):
    query_idx = int(query_idx)
    top_k = int(top_k)

    if use_r1m and not backend.has_r1m:
        raise gr.Error("r1m_10k features not found in data/features/r1m_10k.")

    # Select active database arrays
    if use_r1m:
        db_gem = np.vstack([backend.db_gem, backend.r1m_gem])
        db_codes = np.vstack([backend.db_codes, backend.r1m_codes])
        db_paths = backend.db_paths + backend.r1m_paths
        s2_ranks = backend.s2_r1m_ranks
        s2_inliers = backend.s2_r1m_inliers
        faiss_idx = backend.faiss_r1m
    else:
        db_gem = backend.db_gem
        db_codes = backend.db_codes
        db_paths = backend.db_paths
        s2_ranks = backend.s2_ranks
        s2_inliers = backend.s2_inliers
        faiss_idx = backend.faiss_base

    N = len(db_paths)
    n_base = len(backend.db_paths)

    ok_set, junk_set = set(), set()
    if backend.gnd is not None:
        gnd_q = backend.gnd[query_idx]
        ok_set = set(
            np.concatenate([np.asarray(gnd_q["easy"], dtype=int), np.asarray(gnd_q["hard"], dtype=int)]).tolist()
        )
        junk_set = set(np.asarray(gnd_q["junk"], dtype=int).tolist())

    inlier_map = {}
    t_s1_ms, t_s2_ms = 0.0, 0.0

    # CLIP Baseline
    if method == "CLIP Baseline":
        if not backend.has_clip:
            raise gr.Error("CLIP features (db_clip.npy / q_clip.npy) not found.")
        if use_r1m:
            if backend.r1m_clip is None:
                raise gr.Error("r1m_10k/db_clip.npy not found.")
            db_clip = np.vstack([backend.db_clip, backend.r1m_clip])
        else:
            db_clip = backend.db_clip

        t0 = time.perf_counter()
        scores = db_clip @ backend.q_clip[query_idx]
        ranked_ids = np.argsort(-scores)
        t_s1_ms = (time.perf_counter() - t0) * 1000
        score_vals = {int(i): (float(scores[i]), "-") for i in ranked_ids[:top_k]}
    # FAISS Baseline (IVF-PQ 16B + GeM Re-scoring)
    elif method == "FAISS Baseline (IVF-PQ + GeM)":
        q_vec = backend.q_gem[query_idx : query_idx + 1]
        t0 = time.perf_counter()
        _, I_pq = faiss_idx.search(q_vec, min(int(k1), N))
        cands = I_pq[0][I_pq[0] >= 0]
        gem_scores = db_gem[cands] @ backend.q_gem[query_idx]
        ranked_ids = cands[np.argsort(-gem_scores)]
        t_s1_ms = (time.perf_counter() - t0) * 1000
        score_vals = {int(i): (float(db_gem[i] @ backend.q_gem[query_idx]), "-") for i in ranked_ids[:top_k]}
    # Custom 2-Stage Pipeline (ITQ-128 -> GeM -> RANSAC -> a-QE)
    else:
        t0 = time.perf_counter()
        q_code = backend.q_codes[query_idx]
        hamming = POPCNT_LUT[np.bitwise_xor(db_codes, q_code)].sum(axis=1)
        k1_eff = min(int(k1), N)
        shortlist_k1 = np.argpartition(hamming, k1_eff - 1)[:k1_eff]
        gem_scores = db_gem[shortlist_k1] @ backend.q_gem[query_idx]
        reranked_k1 = shortlist_k1[np.argsort(-gem_scores)]
        t_s1_ms = (time.perf_counter() - t0) * 1000

        # Stage 2: RANSAC re-ranking
        t0 = time.perf_counter()
        k2_eff = min(int(k2), len(reranked_k1))
        verified = []
        if s2_ranks is not None and s2_inliers is not None:
            s2_ids = s2_ranks[query_idx][:k2_eff]
            s2_inl = s2_inliers[query_idx][:k2_eff]
            inlier_map = {int(idx): int(inl) for idx, inl in zip(s2_ids, s2_inl)}

            top_k2 = reranked_k1[:k2_eff]
            verified = [int(i) for i in top_k2 if inlier_map.get(int(i), 0) >= min_inliers]
            verified.sort(key=lambda i: (-inlier_map[i], -float(db_gem[i] @ backend.q_gem[query_idx])))
            ver_set = set(verified)
            unverified = [int(i) for i in top_k2 if int(i) not in ver_set]
            stage2_order = np.array(verified + unverified + list(reranked_k1[k2_eff:]), dtype=np.int32)
        else:
            stage2_order = reranked_k1
        t_s2_ms = (time.perf_counter() - t0) * 1000

        ranked_ids = stage2_order

        score_vals = {}
        for i in ranked_ids[:top_k]:
            ii = int(i)
            g_score = float(db_gem[ii] @ backend.q_gem[query_idx])
            inl_str = f"{inlier_map[ii]} inliers" if ii in inlier_map else "-"
            score_vals[ii] = (g_score, inl_str)

    # Build ordered Top-K visual gallery & dataframe rows
    gallery_items = []
    table_rows = []

    for rank, idx in enumerate(ranked_ids[:top_k], start=1):
        ii = int(idx)
        img_path = db_paths[ii]
        fname = os.path.basename(img_path)
        sim_score, inl_info = score_vals[ii]

        if ii >= n_base:
            status = "🚫 Distractor (R1M)"
            border = "#a855f7"
        elif backend.gnd is None:
            status = "N/A"
            border = "#3b82f6"
        elif ii in ok_set:
            status = "✅ Relevant"
            border = "#22c55e"
        elif ii in junk_set:
            status = "⚠️ Junk"
            border = "#eab308"
        else:
            status = "❌ Non-match"
            border = "#ef4444"

        if os.path.exists(img_path):
            img = Image.open(img_path).convert("RGB")
        else:
            img = Image.new("RGB", (256, 256), color=(40, 40, 40))

        draw = ImageDraw.Draw(img)
        w, h = img.size
        draw.rectangle([0, 0, w - 1, h - 1], outline=border, width=10)

        caption = f"#{rank} | {fname} | Score: {sim_score:.4f}" + (f" ({inl_info})" if inl_info != "-" else "")
        gallery_items.append((img, caption))
        table_rows.append([rank, fname, round(sim_score, 4), inl_info, status])

    summary = (
        f"**Method:** `{method}` | **DB Size:** `{N:,}` images | "
        f"**Stage 1:** `{t_s1_ms:.2f} ms` | **Stage 2:** `{t_s2_ms:.2f} ms` | "
        f"**Total:** `{t_s1_ms + t_s2_ms:.2f} ms`"
    )
    return gallery_items, table_rows, summary


def build_demo(backend):
    selector_items = [(p, f"#{i}: {os.path.basename(p)}") for i, p in enumerate(backend.q_paths)]
    dropdown_choices = [(f"#{i}: {os.path.basename(p)}", i) for i, p in enumerate(backend.q_paths)]

    with gr.Blocks(title="POVa Image Retrieval Demo", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            f"# Instance-Level Image Retrieval Demo\n"
            f"**Dataset:** `{backend.dataset}` | **Image DB:** `{backend.image_db}`"
        )
        selected_q_state = gr.State(value=0)

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. Select Query Image")
                q_dropdown = gr.Dropdown(choices=dropdown_choices, value=0, label="Query Dropdown")
                q_selector_gallery = gr.Gallery(
                    value=selector_items,
                    label="Click thumbnail to select query",
                    columns=4,
                    height=260,
                    object_fit="cover",
                    allow_preview=False,
                )

                gr.Markdown("### 2. Method & Settings")
                method_radio = gr.Radio(
                    choices=[
                        "Custom 2-Stage (ITQ-128 + GeM + RANSAC)",
                        "FAISS Baseline (IVF-PQ + GeM)",
                        "CLIP Baseline",
                    ],
                    value="Custom 2-Stage (ITQ-128 + GeM + RANSAC)",
                    label="Retrieval Method",
                )
                use_r1m_cb = gr.Checkbox(
                    value=False,
                    label="Include +10k R1M Distractors",
                    interactive=backend.has_r1m,
                )
                topk_slider = gr.Slider(1, 50, value=10, step=1, label="Top-K Results")

                with gr.Accordion("Advanced Parameters", open=False):
                    k1_slider = gr.Slider(100, 2000, value=1000, step=100, label="Stage 1 Shortlist (K₁)")
                    k2_slider = gr.Slider(10, 100, value=50, step=5, label="Stage 2 RANSAC Size (K₂)")
                    min_inl_slider = gr.Slider(3, 30, value=10, step=1, label="Min RANSAC Inliers")
                    use_aqe_cb = gr.Checkbox(value=True, label="Enable α-QE")
                    alpha_slider = gr.Slider(0.0, 5.0, value=3.0, step=0.5, label="α-QE Exponent (α)")

                search_btn = gr.Button("Retrieve Top-K Images", variant="primary")

            with gr.Column(scale=2):
                selected_label = gr.Markdown("### Selected Query #0")
                with gr.Row():
                    q_full_preview = gr.Image(label="Full Query Image (Green = Target BBox)", height=210)
                    q_crop_preview = gr.Image(label="Cropped Query Input", height=210)

                summary_md = gr.Markdown()
                gr.Markdown("### Top-K Retrieved Images (Ordered by Rank)")
                result_gallery = gr.Gallery(
                    label="Ordered Top-K Results",
                    columns=5,
                    height="auto",
                    object_fit="contain",
                )
                result_table = gr.Dataframe(
                    headers=["Rank", "Image Filename", "Similarity Score", "RANSAC Inliers", "Status"],
                    datatype=["number", "str", "number", "str", "str"],
                    label="Ordered Top-K Scores Table",
                    interactive=False,
                )

        def on_gallery_select(evt: gr.SelectData):
            return evt.index, evt.index

        q_selector_gallery.select(fn=on_gallery_select, outputs=[selected_q_state, q_dropdown])
        q_dropdown.change(fn=lambda idx: idx, inputs=[q_dropdown], outputs=[selected_q_state])

        search_inputs = [
            selected_q_state,
            method_radio,
            use_r1m_cb,
            topk_slider,
            k1_slider,
            k2_slider,
            min_inl_slider,
            use_aqe_cb,
            alpha_slider,
        ]

        selected_q_state.change(
            fn=lambda idx: get_query_preview(backend, idx),
            inputs=[selected_q_state],
            outputs=[q_full_preview, q_crop_preview, selected_label],
        ).then(
            fn=lambda *args: search_topk(backend, *args),
            inputs=search_inputs,
            outputs=[result_gallery, result_table, summary_md],
        )

        for trigger in [search_btn.click, method_radio.change, topk_slider.change, use_r1m_cb.change]:
            trigger(
                fn=lambda *args: search_topk(backend, *args),
                inputs=search_inputs,
                outputs=[result_gallery, result_table, summary_md],
            )

        demo.load(
            fn=lambda: get_query_preview(backend, 0),
            outputs=[q_full_preview, q_crop_preview, selected_label],
        )
        demo.load(
            fn=lambda *args: search_topk(backend, *args),
            inputs=search_inputs,
            outputs=[result_gallery, result_table, summary_md],
        )

    return demo


def main():
    # fmt: off
    parser = argparse.ArgumentParser(description="Gradio Image Retrieval Demo")
    parser.add_argument("--image-db", type=str, required=True, help="Directory with query/database images (e.g. data/rparis6k/jpg)")
    parser.add_argument("--distractor-db", type=str, default=None, help="Optional directory with R1M distractor images")
    parser.add_argument("--dataset", type=str, default="rparis6k", choices=["roxford5k", "rparis6k"])
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--features-dir", type=str, default="data/features")
    parser.add_argument("--models-dir", type=str, default="data/models")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    # fmt: on

    backend = RetrievalBackend(
        image_db=args.image_db,
        distractor_db=args.distractor_db,
        features_dir=args.features_dir,
        models_dir=args.models_dir,
        dataset=args.dataset,
        data_root=args.data_root,
    )
    demo = build_demo(backend)
    demo.launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
