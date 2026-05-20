# Known Limitations

Architectural properties that are non-trivial to fix and should be disclosed in the paper.

---

## 1. kNN gradient discontinuity

**What:** `torch.topk` (used in `LocalSDFDecoder._aggregate`) is non-differentiable through anchor *selection*. Gradient flows only through the distance-weighted blending weights, not through which anchors were chosen. An anchor that does not appear in any query's top-k neighbourhood receives zero gradient from the SDF path.

**Observable effect:** At initialisation, ~63% of anchors are dead (zero gradient). Without the `revive_dead_anchors` mechanism, organic revival via `coverage_loss` reaches ~86% active by step 3000; the remaining 14% receive no SDF signal.

**Mitigation:** `revive_dead_anchors()` in `anchor_generator.py`. Revived anchors' Adam `exp_avg` / `exp_avg_sq` must be zeroed simultaneously — stale momentum otherwise fights the revival and spikes the dead-anchor count (tested: 5 → 67 dead without the Adam reset).

**Paper disclosure:** "kNN index selection is non-differentiable; we address this with a 3DGS-inspired anchor revival mechanism (§3.4)."

---

## 2. Eikonal violations on sharp geometry

**What:** The eikonal constraint `||∇SDF|| = 1` cannot be satisfied exactly near the edges and corners of sharp objects (boxes, table legs, shelf edges). The SDF is C⁰ but not C¹ at geometric discontinuities. When query points land near a corner, the kNN-weighted MLP interpolates between conflicting anchor neighbourhoods, producing non-unit gradient norms.

**Observable effect:** Sphere training: eikonal converges cleanly to ~0.05 by step 6000. Box training: sustained eikonal violations of 0.65–0.66 persist for ~600 steps at the boundary-crossing phase; settle to ~0.10 near-surface.

**Does not prevent correct reconstruction:** Marching cubes only inspects the zero level set, so the mesh topology is correct even where normals are slightly off.

**Mitigation:** Higher `lambda_eikonal` pushes the network to smooth corners (implicit regularisation). This is the standard tradeoff in neural SDFs; increasing smoothness reduces normal error at the cost of corner sharpness.

**Paper disclosure:** "Our model exhibits the standard neural-SDF bias toward smooth geometry; eikonal violations at sharp edges are expected and do not impair mesh extraction (§5.2, ablation table)."

---

## 3. Surface-restricted eikonal is required

**What:** Evaluating eikonal on all query points (including free-space samples far from the object) causes 20× loss spikes during training. For far-field points, anchor position updates can move a query point across a kNN boundary in a single step, producing an apparently discontinuous gradient change.

**Mitigation:** `surface_restricted_eikonal()` in `overfit_one.py` filters to `|pred_SDF| < τ` (default τ = 0.5) before computing eikonal. The `train_objects.py` eikonal uses all query points (the spike risk is lower with cosine LR decay and gradient clipping), but adding a surface mask to Phase 1 training is a recommended ablation.

**Paper disclosure:** "We restrict eikonal evaluation to the near-surface band |SDF| < τ to avoid gradient spikes from kNN boundary crossings in free space (§3.3)."
