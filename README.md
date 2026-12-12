# POVa – Fast and Scalable Instance-Level Image Retrieval

Tímový projekt POVa 2026/27: Filip Halčišák, Matej Koscelník, Christian Saloň.
Dvojstupňové vyhľadávanie: GeM + binárne kódy (stupeň 1), RootSIFT + RANSAC (stupeň 2).

## Závislosti
- [cnnimageretrieval-pytorch](https://github.com/filipradenovic/cnnimageretrieval-pytorch) naklonovaný do `~/cnnimageretrieval-pytorch`
  - oprava pre Pillow 10+: `cirtorch/datasets/datahelpers.py`: `Image.ANTIALIAS` → `Image.LANCZOS`
  - oprava pre NumPy 2: `cirtorch/utils/evaluate.py`: `np.in1d(` → `np.isin(`
- PyTorch s CUDA, NumPy ≥ 2.0

## Stupeň 1 (Filip)
| Súbor | Čo robí |
|---|---|
| `extract_save.py` | kópia `cirtorch/examples/test.py`, navyše ukladá GeM vektory a exaktný shortlist; skopírovať do `cirtorch/examples/` a spustiť `python3 -m cirtorch.examples.extract_save ...` |
| `extract_train.py` | GeM pre 15 000 náhodných tréningových obrázkov retrieval-SfM-120k |
| `hashing.py` | LSH, PCA-sign, ITQ, `encode(X, model)` |
| `lsh_eval.py` | LSH baseline + spoločné funkcie (Hamming, re-scoring, mAP, recall@K) |
| `itq_eval.py` | porovnanie LSH / PCA-sign / ITQ, `--train cross` alebo `--train sfm` |

## Stupeň 2 (Matej)
| Súbor | Čo robí |
|---|---|
| `stage2_test_sift.py` | sanity test SIFT + RootSIFT párovania na pozitívnom/negatívnom páre |
| `extract_sift.py` | paralelná extrakcia SIFT (≤1000 bodov, `uint8` deskriptory, `(x, y, size, angle)`) + `DiskSIFT` (`mmap_mode='r'`) |
| `geom_verify.py` | vektorizované RootSIFT párovanie (ratio test 0.8) + vlastný 3-bodový afinný RANSAC + `--sanity-check` |
| `stage2.py` | geometrické preradenie shortlistu a sweep `K₂ ∈ {25, 50, 100, 200}`, `min_inliers` |

## Formát dát (`~/cnnimageretrieval-pytorch/data/features/<dataset>/`)
- `db_gem.npy` (N, 2048) float32, `q_gem.npy` (70, 2048) float32 – po whiteningu, L2 normalizované
- `ranks_exact.npy` (70, 1000) int32 – exaktný shortlist (ID od najlepšieho)
- `images.txt`, `queries.txt` – číslo riadku (od 0) = ID obrázka vo všetkých súboroch
- `sift/{db,q}_sift_desc.npy` uint8, `sift/{db,q}_sift_kp.npy` float32, `sift/{db,q}_sift_offsets.npy` int64 – lokálne SIFT príznaky pre stupeň 2 (~132 kB/obrázok)
- `ranks_stage2_<shortlist>_k100.npy`, `inliers_stage2_<shortlist>_k100.npy` (70, 100) int32 – preradený shortlist a počty inlierov zo stupňa 2
- Predpočítané príznaky a výstupy (`features/`): [Google Drive priečinok](https://drive.google.com/drive/folders/11iEWlNPxDGWDVSyoLTA3cobkBQbCtyMh?usp=sharing)

## Výsledky
- `results/hashing_train-*.csv`, `results/stage1.csv`
- `results/stage2_k2_sweep.csv`, `results/stage2_k2_plot.png`
- `results/ransac_sanity_check.csv`, `results/ransac_sanity_check.png`, `results/sift_sanity_check.png`
