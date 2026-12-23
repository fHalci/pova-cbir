# POVa – Fast and Scalable Instance-Level Image Retrieval

Tímový projekt POVa 2026/27 (FIT VUT): **Filip Halčišák** (`xhalci02`), **Matej Koscelník** (`xkosce01`), **Christian Saloň** (`xsalon02`).
Dvojstupňové vyhľadávanie inštancií budov: **ResNet101-GeM + binárne hashovanie (Stupeň 1)** a **RootSIFT + vlastný afinný RANSAC (Stupeň 2)**, porovnané proti **FAISS IVF-PQ** a **CLIP** až po +100k R1M distraktorov.

**GitHub repozitár:** [https://github.com/fHalci/pova-cbir](https://github.com/fHalci/pova-cbir)

## Závislosti a inštalácia
- Python 3.10+, PyTorch s CUDA (pre GPU extrakciu GeM), NumPy ≥ 2.0
- Inštalácia balíkov:
  ```bash
  pip install -r requirements.txt
  ```
- [cnnimageretrieval-pytorch](https://github.com/filipradenovic/cnnimageretrieval-pytorch) naklonovaný do `~/cnnimageretrieval-pytorch`:
  - oprava pre Pillow 10+: `cirtorch/datasets/datahelpers.py`: `Image.ANTIALIAS` → `Image.LANCZOS`
  - oprava pre NumPy 2: `cirtorch/utils/evaluate.py`: `np.in1d(` → `np.isin(`

## Štruktúra projektu

### Stupeň 1 – Globálne deskriptory a binárne hashovanie (Filip)
| Súbor                | Čo robí                                                                                                                             |
| -------------------- | ----------------------------------------------------------------------------------------------------------------------------------- |
| `extract_save.py`    | kópia `cirtorch/examples/test.py`, navyše ukladá multi-scale GeM vektory po whiteningu a `ranks_exact.npy`                          |
| `extract_gem.py`     | dávková GPU extrakcia GeM vektorov pre tréning (`sfm120k_train`) a distraktory (`r1m_10k`, `r1m_100k`)                              |
| `hashing.py`         | LSH, PCA-sign, ITQ (`itq_fit`), `encode(X, model)`, ukladanie/načítanie modelov `(mu, P)` v `.npz`                                  |
| `lsh_eval.py`        | LSH baseline + spoločné funkcie (Hamming, GeM re-scoring, `map_mh`, `recall_at`)                                                    |
| `itq_eval.py`        | porovnanie LSH / PCA-sign / ITQ pre 64/128/256 bitov (`--train cross` alebo `--train sfm`, voliteľne `--distractors`)               |
| `pairs.py`           | generátor pozitívnych/negatívnych párov zo `SfM-120k` pre trénovanie hashovacej vrstvy                                              |
| `train_hash.py`      | naučená hashovacia vrstva `tanh(Wx + c)` inicializovaná z ITQ (kontrastívna + kvantizačná strata) vs. ITQ                           |
| `stage1.py`          | online Stupeň 1: `HammingIndex` (bit-packed XOR+popcount v RAM) → `DiskVectors` (`mmap_mode='r'`) GeM re-scoring → top-K₂ shortlist |
| `ablation_stage1.py` | ablácie Stupňa 1: rozptyl cez 5 náhodných podmnožín SfM-120k (`--part variance`) a sweep `K₁ ∈ [100..10000]` (`--part k1`)          |
| `check_tail.py`      | sanity check evaluácie chvosta za top-K₂ (Stage-1 tail vs. optimistický exact GeM tail)                                             |

### Stupeň 2 – Lokálne príznaky a geometrické overenie (Matej)
| Súbor                     | Čo robí                                                                                                                                                                                             |
| ------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `stage2_test_sift.py`     | sanity test SIFT + RootSIFT párovania na pozitívnom vs. negatívnom páre                                                                                                                             |
| `extract_sift.py`         | paralelná extrakcia SIFT (≤1000 bodov, `uint8` deskriptory, `(x, y, size, angle)`) + `DiskSIFT` (`mmap`), `MultiDiskSIFT` a `OnTheFlySIFT`                                                          |
| `geom_verify.py`          | vektorizované RootSIFT párovanie (`match_rootsift_fast`, ratio 0.8) + vlastný 3-bodový batch RANSAC (`ransac_affine_fast`) + 1-párový RANSAC (`ransac_1pair_affine`) + `--sanity-check` vs. OpenCV  |
| `stage2.py`               | geometrické preradenie shortlistu (`exact` / `stage1_itq128`), sweep `K₂ ∈ {25, 50, 100, 200}` a `min_inliers ∈ {8, 12, 15, 20}`, podpora 10k/100k distraktorov (`--distractor-sift-mode onthefly`) |
| `stage2_ablation.py`      | ablácia rýchlosti a 1-pair vs. 3-point RANSAC pri 500/750/1000 bodoch (zrýchlenie 7.5×–21.3×)                                                                                                       |
| `stage2_100k_decision.py` | empirické porovnanie predpočítaného SIFT (13.4 GB) vs. on-the-fly SIFT na +100k distraktoroch                                                                                                       |

### Baselines, benchmarky a interaktívne demo (Christian)
| Súbor                | Čo robí                                                                                                             |
| -------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `clip_eval.py`       | sémantický baseline OpenCLIP `ViT-B-16` (512D, 2048 B/obr.) na ROxford5k / RParis6k                                 |
| `faiss_eval.py`      | priemyselný baseline FAISS `IndexFlatIP` a `IndexIVFPQ` (8/16/32 B/obr., sweep `nprobe`, s/bez GeM re-scoringu)     |
| `benchmark_all.py`   | jednotné porovnanie CLIP, Exact GeM, FAISS IVF-PQ a vlastnej 2-stupňovej pipeline (`results/benchmark_summary.csv`) |
| `plot_benchmarks.py` | generovanie porovnávacích grafov (`ram_vs_map.png`, `stage2_mp10_boost.png`, `distractor_robustness.png`)           |
| `app.py`             | lokálne Gradio webové demo (výber dopytu, vizualizácia BBoxu, porovnanie metód a farebné vyhodnotenie výsledkov)    |

### Dokumentácia, report a infraštruktúra
- `latex/` – šablóna záverečného reportu (`report.tex`, `literatura.bib`, `Makefile`, `build.ps1`)
- `summary.html` – interaktívny vizuálny sprievodca celým projektom, vstupmi/výstupmi a výsledkami
- `colab_run.ps1`, `colab/` – pomocné skripty pre spúšťanie GPU/Colab úloh

## Spustenie a vyskúšanie webového dema (`app.py`)

Webové demo používa predpočítané príznaky a natrénované hashovacie modely, takže **nepotrebuje GPU ani repozitár `cnnimageretrieval-pytorch`**.

### 1. Stiahnutie natrénovaných modelov a predpočítaných príznakov
Všetky natrénované modely (`models/*.npz`), predpočítané deskriptory (`GeM`, `CLIP`, binárne ITQ kódy) a výstupy Stupňa 2 (`RANSAC` poradia a inliery) sú dostupné v [Google Drive priečinku](https://drive.google.com/drive/folders/11iEWlNPxDGWDVSyoLTA3cobkBQbCtyMh?usp=sharing).

Stiahnuté priečinky umiestnite do `data/` tak, aby vznikla nasledovná štruktúra:
```text
data/
├── features/
│   ├── roxford5k/        # db_gem.npy, q_gem.npy, codes_itq_128_train-cross.npy,
│   │                     # ranks_stage2_*_k100.npy, inliers_stage2_*_k100.npy,
│   │                     # voliteľne db_clip.npy, q_clip.npy, images.txt, queries.txt
│   ├── rparis6k/         # (voliteľné, ak chcete testovať aj RParis6k)
│   └── r1m_10k/          # (voliteľné, ak chcete testovať +10k R1M distraktorov)
├── models/
│   ├── itq_128_train-rparis6k.npz   # model pre roxford5k
│   └── itq_128_train-roxford5k.npz  # model pre rparis6k
├── roxford5k/
│   ├── gnd_roxford5k.pkl
│   └── jpg/              # obrázky datasetu ROxford5k
└── rparis6k/             # (voliteľné) gnd_rparis6k.pkl + jpg/
```

### 2. Obrázky datasetu (`ROxford5k` / `RParis6k`)
Ak ešte nemáte surové obrázky, stiahnite si `jpg/` a ground-truth súbor `gnd_roxford5k.pkl` (príp. `gnd_rparis6k.pkl`) zo stránky [Revisited Oxford and Paris (`cmp.felk.cvut.cz/revisitop`)](https://cmp.felk.cvut.cz/revisitop/) a vložte ich do `data/roxford5k/` (resp. `data/rparis6k/`).

### 3. Inštalácia balíkov
Odporúčame vytvoriť virtuálne prostredie a nainštalovať závislosti:

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install gradio faiss-cpu numpy Pillow   # stačí pre samotné demo
# alebo pre všetky skripty v projekte:
# pip install -r requirements.txt
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install gradio faiss-cpu numpy Pillow
```

### 4. Spustenie aplikácie
Pre **ROxford5k**:
```bash
python app.py --image-db data/roxford5k/jpg --dataset roxford5k --data-root data --features-dir data/features --models-dir data/models
```
Pre **RParis6k** (prípadne s `+10k` R1M distraktormi cez `--distractor-db`):
```bash
python app.py --image-db data/rparis6k/jpg --dataset rparis6k --data-root data --features-dir data/features --models-dir data/models --distractor-db data/r1m_10k/jpg
```
Po spustení otvorte v prehliadači adresu **`http://127.0.0.1:7860`**.

### 5. Čo si v aplikácii vyskúšať
- **Výber dopytu (Query):** v ľavom paneli vyberte dopyt cez rozbaľovací zoznam alebo kliknutím na náhľad; vpravo sa zobrazí celý obrázok so zeleným ohraničením cieľovej budovy (*Target BBox*) a vyrezaný vstup (*Cropped Query*).
- **Porovnanie metód:** prepínajte medzi `Custom 2-Stage (ITQ-128 + GeM + RANSAC)`, `FAISS Baseline (IVF-PQ + GeM)` a `CLIP Baseline` (ak sú v `features/<dataset>/` aj `*_clip.npy`).
- **Odolnosť voči distraktorom:** ak máte stiahnutý `r1m_10k`, zaškrtnite `Include +10k R1M Distractors` a sledujte vplyv na výsledky a latenciu.
- **Ladenie parametrov (*Advanced Parameters*):** upravte `Top-K Results`, veľkosť shortlistu Stupňa 1 (`K₁`), počet obrázkov pre RANSAC (`K₂`) a `Min RANSAC Inliers`.
- **Vyhodnotenie:** nad galériou uvidíte latenciu Stupňa 1 a Stupňa 2 v milisekundách; jednotlivé výsledky sú farebne orámované podľa ground-truth (`✅ Relevant` zelená, `⚠️ Junk` žltá, `❌ Non-match` červená, `🚫 Distractor` fialová) spolu s tabuľkou skóre a počtom RANSAC inlierov.

## Formát dát (`data/features/<dataset>/`)
- `db_gem.npy` `(N, 2048)` `float32`, `q_gem.npy` `(70, 2048)` `float32` – po whiteningu, L2 normalizované
- `ranks_exact.npy` `(70, 1000)` `int32` – exaktný GeM shortlist
- `codes_<method>_<b>_train-<src>.npy` `(N, b/8)` `uint8` – bit-packed binárne kódy pre RAM
- `ranks_stage1_<tag>.npy` `(70, K2)` `int32`, `ranks_stage1_full_<tag>.npy` `(N, 70)` `int32` – výstupy Stupňa 1
- `images.txt`, `queries.txt` – číslo riadku (od 0) = jednotné ID obrázka vo všetkých súboroch
- `sift/{db,q}_sift_desc.npy` `uint8`, `sift/{db,q}_sift_kp.npy` `float32`, `sift/{db,q}_sift_offsets.npy` `int64` – lokálne SIFT príznaky pre Stupeň 2 (~132 kB/obr.)
- `ranks_stage2_<shortlist>_k100.npy`, `inliers_stage2_<shortlist>_k100.npy` `(70, 100)` `int32` – preradený shortlist a počty inlierov zo Stupňa 2
- Predpočítané príznaky (`features/`), natrénované modely (`models/`) a výstupy Stupňa 2: [Google Drive priečinok](https://drive.google.com/drive/folders/11iEWlNPxDGWDVSyoLTA3cobkBQbCtyMh?usp=sharing)

## Výsledky (`results/`)
- **Stupeň 1:** `hashing_train-cross.csv`, `hashing_train-sfm*.csv`, `learned_train.csv`, `learned_vs_itq*.csv`, `stage1.csv`, `ablation_k1*.csv`, `ablation_variance.csv`
- **Stupeň 2:** `sift_sanity_check.png`, `ransac_sanity_check.{csv,png}`, `stage2_k2_sweep*.csv`, `stage2_k2_plot*.png`, `stage2_speed_ablation.{csv,png}`, `stage2_100k_sift_decision.csv`, `stage2_tail_fix.csv` (`stage2_k2_sweep_r1m_100k.csv` je spred opravy chvosta Stupňa 1; správne čísla pre +100k ITQ + RANSAC sú v `results/stage2_tail_fix.csv`)
- **Baselines & súhrn:** `clip_baseline.csv`, `faiss_baseline.csv`, `benchmark_summary.csv`, `ram_vs_map.png`, `stage2_mp10_boost.png`, `distractor_robustness.png`
