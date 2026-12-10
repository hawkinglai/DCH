# DCH v3 Pre-Registered Frozen Protocol (`v3-frozen-prereg`)

**Timestamp:** 2026-12-06 (committed & tagged strictly BEFORE downloading or extracting features for the three untouched confirmation benchmarks).
**Purpose:** Execute the four-step confirmatory protocol requested in the MLJ referee audit (`dch-probe-audit.md`, Section 1.3): freeze one unified, parameter-free-across-modalities configuration, evaluate it ONCE without peeking on three untouched benchmarks with published hierarchies, treat all eleven prior benchmarks (including Places365) as exploratory, and scope the final manuscript claims strictly to what the confirmation run shows.

---

## 1. Single Frozen Configuration (`dch_v3/core.py`)
- **Feature extraction:** pure fp32 (`allow_tf32=False`), zero missing checkpoint keys asserted, row-$\ell_2$ normalized per backbone.
  - Visual benchmarks: `DINOv2 ViT-g/14` + `CLIP ViT-L/14` (equal arithmetic probability fusion `0.5*(a+b)/row_sum`).
  - Text benchmarks: `BAAI/bge-large-en-v1.5` + `intfloat/e5-large-v2` (fp32, max 512 tokens, `"passage: "` prefix for E5, equal arithmetic probability fusion).
- **Scale-invariant sharpness rule (`Dgap`):**
  $$\gamma_\ell = \frac{\kappa}{\Delta_s^{(\ell)}}, \qquad \kappa = 4.0 \text{ (fixed globally across all backbones and modalities)}$$
  where $\Delta_s^{(\ell)} = \operatorname{median}_{i \in \mathcal{Q}_{\text{cal}}}(\max_{m \in \mathcal{M}\setminus\{i\}} s_{im}^{(\ell)} - \frac{1}{|\mathcal{M}\setminus\{i\}|}\sum_{m \in \mathcal{M}\setminus\{i\}} s_{im}^{(\ell)})$, using all queries if $|\mathcal{Q}| \le 20{,}000$ else $20{,}000$ queries drawn uniformly without replacement (`np.random.default_rng(0)`), against the full memory bank (self excluded under LOO).
  - Justification of $\kappa = 4$: direct physical unit conversion of the prior default $\gamma = 5$ on DINOv2 ($5\Delta_s \in [3.7, 4.4]$ on CIFAR-100, CUB-200, ImageNet-1K), NOT chosen by selecting a development peak. Prior exploratory sweeps ($\kappa \in \{3..10\}$, rules S1 and S3) are disclosed explicitly in the paper.
- **Unified softened linear-probe rule:** $\tau = \Delta_z / \kappa$ with the exact same $\kappa = 4.0$, where $\Delta_z = \operatorname{median}_i(z_i^{\max} - \bar{z}_i)$, followed by identical DCH post-processing.
- **Composite empty-source switch:** Compute hard assignments under the sum kernel (`Dgap`, $\kappa = 4$). If $\mathrm{Empty}(\mathrm{sum}) \le 0.05$, keep sum kernel $P$; if $\mathrm{Empty}(\mathrm{sum}) > 0.05$, switch to class-mean kernel $\bar{P}$ at the same $\gamma_\ell$.
- **Debiasing & scaling:** `QI-micro` quasi-independence IPF (`tol=1e-10`, `maxit=200`, explicit convergence & non-existence flags), positive residual $R = \max(Q - E/n, 0)$ with zero diagonal, `row-L2` scaling (zero-residual active sources kept at zero and logged).
- **Tree & linkage:** Active-source `UPGMA` (`method="average"`) on symmetrized max-normalized $\hat{R}_{\mathcal{A}\mathcal{A}}$; remaining empty sources (if any even after $\bar{P}$ switch) inherit host label via 3-stage deterministic rule: (1) $\arg\max_{a\in\mathcal{A}} \hat{R}_{ae}$ if $>0$, (2) $\arg\max_{a\in\mathcal{A}} Q_{ae}$ if $>0$, (3) $\arg\max_{a\in\mathcal{A}} \langle \hat{\mu}_a^{\text{bb}}, \hat{\mu}_e^{\text{bb}} \rangle$ (ties broken by smallest index).
- **Control linkage (NOT headline):** `Control_WardRh` (Ward on rows of $\hat{R}_{\mathcal{A}}$) recorded strictly in the control table with no bolding.

## 2. All 10 Centroid Baselines (A2-Fixed Exact Manuscript Definition)
- **Sample-concatenated (`sc`):** $x_i^{\text{sc}} = \mathrm{l2}([x_i^{(1)}, x_i^{(2)}])$, class centroid $\mu_c = \mathrm{mean}_{i\in I_c} x_i^{\text{sc}}$, global sample mean $\bar{x} = \mathrm{mean}_i x_i^{\text{sc}}$; variants `sc_plain` (UPGMA), `sc_mc` (UPGMA on $\mathrm{l2}(\mu_c-\bar{x})$), `sc_ward` (Ward on $\mathrm{l2}(\mu_c)$), `sc_mc_ward` (Ward on $\mathrm{l2}(\mu_c-\bar{x})$), `sc_csls` (UPGMA on CSLS $k=\min(10, K-1)$).
- **Equal-backbone (`bb`):** per-backbone $\mu_c^{(\ell)}$ and global sample mean $\bar{x}^{(\ell)}$; `bb_plain` $= \mathrm{l2}([\mathrm{l2}(\mu_c^{(1)}), \mathrm{l2}(\mu_c^{(2)})])$, `bb_mc` $= \mathrm{l2}([\mathrm{l2}(\mu_c^{(1)}-\bar{x}^{(1)}), \mathrm{l2}(\mu_c^{(2)}-\bar{x}^{(2)})])$; five variants `bb_plain`, `bb_mc`, `bb_ward`, `bb_mc_ward`, `bb_csls`.

## 3. Three Untouched Confirmation Benchmarks (Run ONCE at Frozen Configuration)
All three benchmarks have **never been touched** by any DCH variant, have **published official hierarchies** (zero author-built WordNet mappings), and have verified backbone pretraining provenance:
1. **DomainNet (Multi-domain visual — Peng et al., ICCV 2019):**
   - Split: official `train` split (`409,832` images across all 6 visual domains: clipart, infograph, painting, quickdraw, real, sketch; `345` classes), LOO cache.
   - Official hierarchy: Peng et al. (ICCV 2019) Appendix Table **24 divisions** (`Appendix/z_table_11_12_13.tex`). Two table-duplicate classes (`bandage`, `nail`, listed under both `Tool` and `Office`) are dropped when scoring (**343 classes, 24 divisions**); sensitivity checks assign both to `Tool` / `Office` and exclude the 13-class `Others` catch-all division.
   - **Primary endpoint:** Class-NMI at $K_c = 24$ on the 343 single-division classes.
   - Backbone audit: Absent from DINOv2 LVD-142M (`Oquab et al. 2023`, Table 15 / `supp-data.tex`); CLIP WIT-400M is undisclosed web data.
2. **NABirds (Fine-grained visual — Van Horn et al., CVPR 2015, Cornell Lab of Ornithology):**
   - Split: official `train` split (`23,929` images, `555` leaf classes, min 4 / max 60 images per class), LOO cache.
   - Official hierarchy: Cornell `hierarchy.txt` strict rooted tree (`1011` nodes, `0` multi-parent conflicts; all 555 leaves have depth $\ge 3$). Coarse levels: **Depth 1 ($K_1 = 22$ avian groups)** and **Depth 2 ($K_2 = 228$ groups)** (Depth 3 = 495 recorded as secondary fine-level diagnostic).
   - **Primary endpoint:** mean Class-NMI across Depth 1 ($K_1 = 22$) and Depth 2 ($K_2 = 228$), evaluated jointly.
   - Backbone audit: Absent from DINOv2 LVD-142M (`Oquab et al. 2023`, Table 15); CLIP WIT-400M is undisclosed web data.
3. **DBpedia Classes (Text — `DeveloperOats/DBPedia_Classes`, DBpedia Ontology):**
   - Split: official `DBPEDIA_train.csv` (`240,942` Wikipedia articles, `0` empty texts, `219` L3 leaf classes, min 129 / max 1,924 docs per class), LOO cache.
   - Official hierarchy: strict 3-level DBpedia ontology (`L1 = 9`, `L2 = 70`, `L3 = 219`, `0` multi-parent conflicts).
   - **Primary endpoint:** mean Class-NMI across L1 ($K_1 = 9$) and L2 ($K_2 = 70$), evaluated jointly.
   - Backbone audit: Both BGE-large-en-v1.5 and E5-large-v2 pretrain on English Wikipedia text without DBpedia ontology supervision.

## 4. Statistical Inference & Decision Rule
- For every confirmation dataset, compute paired **joint class-level bootstrap** ($B = 1000$, `seed = 0`, resampling $0\dots K-1$ once per draw across all reference levels simultaneously) of `DCH v3` against each of the 10 centroid baselines + `Global-Prior` + `Raw` + `Unscaled`, reporting point diff, bootstrap bias, percentile/basic/BCa 95% CIs, raw two-sided $p$, and **Holm–Bonferroni adjusted $p$ across the 10 centroid baselines**.
- **Scope decision rule (Section 1.3 of audit):**
  - If `DCH v3` achieves Holm-significant ($p_{\text{Holm}} < 0.05$) wins over the **strongest centroid baseline** on **at least 2 of the 3** untouched confirmation benchmarks, frame the paper around replicated wins with honest modality boundaries.
  - Otherwise, frame the paper as a **comparative and mechanistic study** of response-based vs. centroid hierarchies (centering the unified Softness Law across caches and probes, scale-invariant $\Delta_s$ calibration, fast $O(m)$-subsampled cache trees, and where response-based hierarchies win vs. lose).

## 5. Exploratory Benchmarks (Explicitly Labeled Exploratory)
All eleven previously touched benchmarks — ImageNet-1K, CIFAR-100, CUB-200, iNaturalist21 (`mpf300` & `full`), FGVC-Aircraft, WOS-46985, 20 Newsgroups, ShapeNet55, ModelNet40, ScanNet200, and Places365 — are reported explicitly as exploratory, with full $\kappa \in \{2, 3, 4, 6, 8, 10, 16\}$ curves, A2-fixed 10 centroid baselines (including exact `MC_Ward`), multi-seed `Dgap` subsampling curves with same-sample centroids, joint bootstrap CIs, and softened-probe controls.
