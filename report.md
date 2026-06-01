# SolveMe Triangle Classification — Final Report

## 1. Best model
- **Selected:** `cnn_mlp__sigmoid`  with threshold = 0.230
- D_test MCC ≈ 0.3999, balanced accuracy ≈ 0.7117,
  ROC-AUC ≈ 0.7621, robustness_gap (D_test-D_guard MCC) ≈ 0.0300.

Selection rule: composite percentile rank over MCC + balanced accuracy + (1-log_loss) + (1-|robustness_gap|).
Accuracy is deliberately not used as the headline metric because the dataset is 70/30 imbalanced.

## 2. Top-5 in-distribution models (D_test, by MCC)
               model    mcc  balanced_accuracy  roc_auc  log_loss  robustness_gap
   cnn_mlp__isotonic 0.3999             0.7120   0.7595    0.5809          0.0320
    cnn_mlp__sigmoid 0.3999             0.7117   0.7621    0.5033          0.0300
xgb_cnn_emb__sigmoid 0.3954             0.7076   0.7550    0.5235          0.0256
             cnn_mlp 0.3934             0.7125   0.7621    0.5625          0.0268
     cnn_mlp_gan_aug 0.3899             0.7107   0.7620    0.5872          0.0303

## 3. Most-robust models (smallest |robustness_gap|)
                model    mcc  balanced_accuracy  robustness_gap
       dummy_majority 0.0000             0.5000          0.0000
            ae_logreg 0.0000             0.5000          0.0000
xgb_cnn_emb__isotonic 0.3604             0.6956          0.0042
    xgb_fusion_cnn_ae 0.2231             0.5966          0.0050
      stacking_logreg 0.2321             0.5903          0.0081

## 4. Why other approaches were rejected
- **Dummy majority** — 0 recall on the positive class; included as a floor only.
- **LogReg / XGB on raw pixels** — no spatial inductive bias; flatten kills locality.
- **PCA features** — keeps variance, not class structure; useful as denoiser, not as
  primary feature.
- **CNN-only** — strong, but a single learned head can be brittle; ensembles and tree
  refinement on its embeddings stabilise the decision.
- **GAN-augmented CNN** — methodology demonstrated; on CPU at 28×28 the generator
  produced low-fidelity samples (see `results/section10_gan_samples.png`). Result is
  reported honestly in the comparison table; gain or loss is small and unreliable.

## 5. Failure modes (from SHAP + error analysis)
- The CNN embedding dimensions with highest |SHAP| drive most of the decisions. Misclassified
  examples typically excite the same dimensions as correct ones but with smaller magnitude,
  suggesting the model is in the right *feature space* but its decision boundary is fuzzy
  near edge cases.
- Reconstruction-error OOD AUROC between D_test and D_guard ≈ 0.493 — close to 0.5,
  consistent with both splits being in-distribution (which they are, by construction).

## 6. Robustness evidence
The robustness scatter plot (`results/section13_robustness_scatter.png`) compares each model's
D_test MCC against its D_guard MCC. Models near the diagonal generalise well; models far below
it overfit to D_test.

## 7. Pythagorean-rule compliance
No section of this notebook computes side lengths, angle measurements, `a²+b²` quantities, or
any deterministic geometric test for right-angledness. SHAP feature importance is expressed in
*learned embedding dimensions*, not geometric primitives. Per-class image statistics in Section 1
are pixel-level descriptors only (intensity / coverage / colour-channel means).

## 8. Hardware & runtime notes
- Machine: Intel i7-8665U laptop CPU, 16 GB RAM, integrated GPU (no CUDA).
- Model resolutions chosen for CPU: 32×32 grayscale for tabular/linear/PCA paths, 64×64
  grayscale for the CNN, 28×28 for the GAN, 32×32 for the autoencoder.
- These resolutions are aggressive downscales from the 256×256 generator output and are the
  primary practical compromise. On a GPU the candidate would re-run with 128×128 or 256×256.

## 9. What we would improve with more time
1. **Higher-resolution CNN** (128×128 colour) — the current 64×64 grayscale loses ink density
   cues that may matter for the right-angle pattern.
2. **Stronger augmentation** (shear, perspective warp, contrast jitter) for true robustness.
3. **Self-supervised pretraining** with SimCLR or DINO on `D_world` instead of a plain AE —
   contrastive objectives typically learn cleaner shape features than reconstruction.
4. **Longer Optuna search** (200+ trials, parallel) and a *joint* search over CNN
   hyperparameters too, not only the XGB-on-embedding head.
5. **GAN at 64×64 for 30+ epochs** on a GPU, then ablate the contribution of GAN augmentation
   under matched compute.

## 10. Files in `results/`
- `dataset_index.csv`, `split_indices.json`, `split_indices.csv` — data + splits
- `model_comparison.csv` — every model × split row with mandatory metric columns
- `final_predictions.csv` — per-sample predictions across all models
- `best_params.json` — Optuna best hyperparameters
- `manual_predictions.json` — the two final hand-drawn predictions
- `env.json` — Python / library versions
- Section figures: `section1_…`, `section2_…`, etc.
