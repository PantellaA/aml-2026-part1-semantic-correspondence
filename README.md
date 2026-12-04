# AML Challenge 2026/27 – Part 1: Semantic Correspondence

**Team: Tinder for Keypoints** (Sapienza University of Rome, Advanced Machine Learning)

This repository contains our final model for Part 1 of the course Kaggle challenge.

**Task.** Given a source image with a keypoint and a target image of the same category, predict where the same semantic point is in the target.
- Data: a subset of SOCO with 2495 train queries (392 pairs) and 577 test queries (98 pairs).
- Metric: PCK@0.10.

## Final result

| | OOF on train (5 folds) | Public LB (202 queries) | Private LB (375 queries) |
|---|---|---|---|
| **V51S (this repo)** | **0.7515** (1875/2495) | 0.71287 | **0.79733** |
| V49S (our other selection) | 0.7451 (1859/2495) | 0.71782 | 0.79466 |

V49S is the same ensemble without the four Gaussian-target variants. On the whole test set (577 queries) the two submissions are tied at 443 correct, and they disagree on only 4 queries. We keep V51S because it has the better OOF and private scores.

**Final position: 6th** on the private leaderboard. The top-3 teams scored between 0.843 and 0.856.

## How we got here

Main milestones out of our 65 submissions:

| stage | what changed | public | private |
|---|---|---|---|
| step 1 | frozen DINOv3 ViT-B, cosine similarity | 0.213 | 0.259 |
| step 2 | input resolution 768 px | 0.272 | 0.400 |
| step 3 / 3.5 | object ROI crop + adaptive global/crop fusion | 0.332 | 0.451 |
| step 3.75 | ViT-L | 0.371 | 0.491 |
| step 4 | learned projection heads | 0.460 | 0.659 |
| step 9B | quadratic sub-patch refinement | 0.500 | 0.661 |
| step 11A | DINOv3-L + DINOv2 fused at candidate level | 0.530 | 0.640 |
| step 20B / 21 | cross-view consensus over 12 candidates | 0.559 | 0.696 |
| V9 restart | simpler DINOv2-L pipeline (798 px) | 0.624 | 0.693 |
| V18C | ROI + transitive heads, DINOv2-L + C-RADIOv4 | 0.663 | 0.688 |
| V20S | ROI on all queries | 0.639 | 0.739 |
| V25S | first exemplars from train added to the query map | 0.663 | 0.763 |
| V38S | exemplars, bridges, metric-aware decoding | 0.683 | 0.787 |
| V44S → V51S | LoRA fine-tuning (see below) | 0.688 → 0.713 | 0.805 → 0.797 |

Over the whole history, public and private agree well (Spearman 0.81 over 65 submissions), but single steps can disagree a lot. Two examples:
- The V9 restart looked like +0.065 on public, but on private it was equal to step 21.
- V20S looked worse than V18C on public (−0.025), but was much better on private (+0.051).

## Method

1. **Object ROI.**
   - All source keypoints of a pair vote for the region of the target that contains the object.
   - Source and target are cropped around the object, so the parts get more pixels.
2. **Two pretrained backbones.**
   - **DINOv2-L/14** at 798 px (57×57 patch grid).
   - **C-RADIOv4-SO400M** at 1024 px (64×64 grid).
   - Each one has a small residual projection head (rank 128).
3. **LoRA fine-tuning** (r = 16) of the last 4 transformer blocks (8 in one variant).
   - Trained per fold, only on the provided train pairs. The training set also includes transitive pairs built by chaining annotated train pairs.
   - Loss: InfoNCE between the source keypoint descriptor and the target cells.
   - **Hard negatives (V49).** About one error in three landed exactly on *another annotated keypoint of the same pair* (left/right, symmetric parts). We added a loss term with a softmax restricted to the keypoints of the pair, which teaches the model to separate them.
   - **Gaussian target (V51).** Cross-entropy towards a 7×7 Gaussian around the true cell, instead of one positive cell (Zhang et al., TPAMI 2025). It mostly adds diversity to the ensemble.
4. **Exemplars and bridges.** Besides the query keypoint itself, the target is also queried with:
   - **E3:** the 3 best-matching annotated keypoints in the most similar train images, always from other folds;
   - **BW, "bridges":** the same part annotated in other train images, found by following the train annotations.
   - Map of one variant: `z(own) + 3·z(E3) + z(BW)`.
5. **Ensemble.**
   - Each *variant* combines one DINOv2 model with one RADIO model; the two maps are z-scored and averaged, over the original and the horizontally flipped image.
   - V51S averages 14 variants with equal weights. Learned fusion weights and a small CNN on the maps were worse on OOF.
6. **Metric-aware decoding.**
   - softmax over the map;
   - probability mass inside an ellipse of radius 0.07 × the estimated object scale (a small Ridge + LightGBM model fitted nested on train);
   - take the best cell;
   - sub-cell refinement.

### Where the gains came from (OOF, out of 2495)

| step | OOF | Δ |
|---|---|---|
| V38S: frozen backbones + heads, exemplars, bridges, metric-aware decoding | 1779 | |
| V44S: + LoRA on DINOv2 | 1792 | +13 |
| V45S: + LoRA on RADIO | 1838 | +46 |
| V46S: + second RADIO seed | 1847 | +9 |
| V49S: + hard negatives | 1859 | +12 |
| V51S: + Gaussian target | 1875 | +16 |

**Tried without a reliable gain:**
- fine-tuning on crops;
- DINOv3-L;
- a stronger hard-negative weight;
- backbones fine-tuned on SPair-71k / AP-10k;
- C-RADIOv4-H;
- category-filtered or larger exemplar sets;
- a full-image pipeline;
- a new scale estimator;
- learned map fusion;
- a pair-geometry peak selector.

Before this pipeline, earlier attempts with frozen features also gave nothing: Stable Diffusion features, SAM masks, a learned reranker, multi-layer features.

## Validation, and what the private leaderboard taught us

- **How we chose.** Every choice was made on 5-fold out-of-fold predictions, with pair-level bootstrap confidence intervals, never on the public score.
  - Fold-*k* models never see fold *k*, and exemplars always come from other folds.
  - Each test pair is predicted on its own, with the average of the 5 fold models. No information from other test pairs is used.
- **OOF predicted the test; public did not predict private.** Across our 46 single variants, OOF rank-correlates with the score on the full test set (Spearman 0.40, p = 0.006). The public score does not predict the private one (−0.15).
- **The public part of the test was harder:** around 0.71 on public against around 0.80 on private. That explains the stable OOF→public gap we saw during the competition.
- **Small sets are noisy.** V44S scored the highest private of all our submissions (0.805), but on the full test set it is 2 queries behind V51S (paired bootstrap 95% CI [−8, +12]).

All submissions, with OOF, public, private and full-test scores: [`results/scores.csv`](results/scores.csv).

## Reproducing the submission

**Exact replication (CPU, about 2 minutes).**
- Notebook: [`notebooks/AML_Part1_V51S_final.ipynb`](notebooks/AML_Part1_V51S_final.ipynb).
- It rebuilds `submission.csv` byte-for-byte from the similarity maps saved by the training notebooks (`AML_PART1_FINAL_MAPS`, about 360 MB, not stored in this repo because of size and competition data).
- It also checks that the OOF score is exactly 1875/2495.

**Full retraining (Kaggle T4, about 4–5 h per notebook).** Run the notebooks in [`training/`](training/) in order: V44 → V45 → V46 → V49 → V51.
- Each one trains its LoRA models and saves its maps.
- They need the competition data and our shared inputs: folds, transitive pairs, ROI boxes, retrieval embeddings, heads.
- GPU training is not bit-exact, so a full retrain gives almost the same maps (a few queries of difference in OOF).
- The training notebooks have comments in Italian.

**Where the shared inputs come from.** [`pipeline_origin/`](pipeline_origin/) contains:
- the earlier notebooks: V18 (folds, keypoints), V19 (transitive pairs, heads), V20 (ROI boxes), V21 (embeddings), V32 (exemplars and bridges);
- the local scripts:
  - transitive pairs: `trans_build.py`;
  - scale estimator: `v37_scale.py`;
  - decoding: `v38_robust.py`;
  - final fusion: `v51_fuse.py`;
  - kit export: `export_kit.py`.

## Repository structure

```
notebooks/        AML_Part1_V51S_final.ipynb – rebuilds the final submission and checks it
training/         the five Kaggle training notebooks (LoRA models + saved maps)
pipeline_origin/  notebooks and scripts that produced the shared inputs
results/          submission_v51s.csv, scores.csv
```

## Rules

- We used only the provided training data, plus public pretrained checkpoints (DINOv2, C-RADIOv4).
- No test labels were used.
- No information was shared between test pairs.

## References

- Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision*, 2023.
- NVIDIA, *C-RADIOv4* (AM-RADIO family), Hugging Face `nvidia/C-RADIOv4-SO400M`.
- Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, 2021.
- Zhang et al., semantic correspondence with Gaussian targets, TPAMI 2025.
