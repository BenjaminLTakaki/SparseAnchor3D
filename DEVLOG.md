# SparseAnchor3D Development Log

Running record of architectural decisions, bugs found, fixes applied, and what each taught us. This is the rough draft of the methods section and ablation story.

---

## Session 1 — Architecture scaffold and Phase 0 setup

**Date:** 2026-05-20

**What was built:**
Full repository scaffold: SparseAnchorGenerator (14.8M, 6-layer cross-attn, dim=384), LocalSDFDecoder (0.3M, kNN-weighted MLP, k=8), SceneDecomposer (6.7M, DETR-style 6-layer decoder, dim=256), SparseAnchor3DModel composer with frozen DINOv2-base and CameraEstimator (6D rotation). All losses: SDF, eikonal, normal, coverage, diversity, silhouette (nvdiffrast-optional).

**Param count note:**
Blueprint estimated ~80M for the anchor generator. Actual: 14.8M. The math for 6 layers × 384 dim is ~2.4M/block × 6 = 14.4M. Blueprint inflated by ~5x. Not a problem — 14.8M is sufficient for Phase 1 object tasks. If it underfits on real CAD diversity, bump anchor_dim to 512 → ~43M.

---

## Session 2 — Eikonal debugging: two init bugs

**Date:** 2026-05-20

**Symptom:** `overfit_one.py` reported `eikonal_loss = 0.9999` at step 0.

**Diagnosis:**
`eikonal_loss` computes `mean((||∇SDF|| - 1)²)`. A value of 0.9999 means `||∇SDF|| ≈ 0`, not `≈ 1`. Two bugs combined to cause this:

**Bug 1 — SDF decoder output head zero-init:**
`LocalSDFDecoder._init_weights` applied Kaiming to all layers, then overrode the output head with `nn.init.normal_(weight, 0, 1e-4)`. With near-zero output weights, the network produces constant output (mean=0.00003, std=0.00003), so `∂SDF/∂x ≈ 0` everywhere. The eikonal loss correctly flags this as a violation: `(0 - 1)² = 1`.

**Fix:** Remove the special-case override. Let Kaiming apply uniformly.

**Bug 2 — Anchor generator feat_head zero-init:**
`SparseAnchorGenerator._init_weights` zero-initialized the output of all three heads (pos, scale, feat). The `feat_head` zeros out 64 of the 68 SDF decoder input dimensions. With most of the input near-zero, the SDF decoder effectively only operates on the 4-dimensional positional input (local_offset + mean_dist). Kaiming-initialized weights cannot compensate for 94% zero input — the output and its gradients are suppressed.

**Fix:** Only zero-init `scale_head` (where `sigmoid(0) × max_scale = 0.5 × max_scale` is a sensible default). Leave `pos_head` and `feat_head` with Kaiming init.

**After fixes:**
- `anchor_pos` spread: std=0.55 (was ~0)
- `anchor_feat` spread: std=0.58 (was ~0)
- `||∇SDF||` mean: 0.047 (was 0.00006)
- Gradient flow confirmed: sdf_loss drops 0.12 → 0.08 in 20 random steps

**Note on 0.047 gradient norm:**
This is not 1.0 (the Eikonal target), but it's non-zero and trainable. The remaining suppression comes from the kNN operation being non-differentiable through anchor selection — gradients only flow through the distance-weighted blending path, not through which anchors were chosen. This is a known property of kNN-based methods, not a bug. Gradient norm grows toward 1.0 as the SDF learns.

**What this teaches us about the architecture:**
Initialization interacts with the kNN bottleneck in a multiplicative way: if either the feature inputs or the output head are near-zero at init, the decoder becomes constant, its gradients vanish, and the eikonal loss locks at 1.0 with no recovery path. The fix is minimal — Kaiming throughout, zero-init only for the head whose default output is semantically meaningful (scale_head: sigmoid(0) = 0.5). This principle generalises: any head whose zero-output is a valid default should be zero-inited; all others should start with Kaiming.

---

## Session 3 — Surface-restricted eikonal

**Date:** 2026-05-20

**Symptom:** Eikonal loss spiked 20x within a single step (0.10 → 2.06) during overfitting.

**Root cause:**
Eikonal was evaluated on all 1536 query points, including 512 free-space samples far from the object surface. For far-field points, `||∇SDF||` depends on which anchors are in the kNN neighborhood. As anchor positions shift during training, a query point can jump between anchor neighborhoods in a single step — causing an apparently discontinuous change in predicted SDF gradient. The kNN boundary crossing creates a synthetic spike that isn't a real SDF violation.

**Fix:** Surface-restricted eikonal. Only compute eikonal on query points where `|pred_SDF| < threshold` (default: 0.5). Far-field SDF gradients are arbitrary and don't affect marching cubes (which only sees the zero level set).

**Implementation:** `surface_restricted_eikonal()` in `overfit_one.py`. Filters to near-surface subset, runs a separate decoder forward on that subset, computes gradient norms, returns `mean((||∇||−1)²)` only over those points. If fewer than `min_pts=32` near-surface points exist, returns 0 (safe for early training).

**Result:** No 20× spikes in 6000-step run. Eikonal trajectory: 0.97 → 0.21 → 0.05 (smooth, monotone).

**Paper note:** This should be in the method section. "We restrict eikonal evaluation to the near-surface band `|SDF| < τ`" is a one-sentence fix that prevents a real failure mode.

---

## Session 4 — Dead anchor problem and revival

**Date:** 2026-05-20

**Discovery:**
Anchor activity diagnostic added to `overfit_one.py`. At initialization: **only 37% of 256 anchors are in any query's top-k neighborhood**. The other 63% receive zero gradient from the SDF path — they are dead from step 0.

**Why:** kNN index selection (`torch.topk`) is non-differentiable. An anchor not selected for any query contributes nothing to the loss and gets no update. As the remaining anchors cluster near the surface, the spatial gap between them and unselected anchors can widen, permanently excluding the dead anchors.

**Organic revival:** The `coverage_loss` penalizes anchors far from the GT surface, which organically moves dead anchors. Over 3000 steps, organic revival brings utilization from 37% → 86%. The diversity_loss prevents the active anchors from clustering together.

**Revived with manual mechanism:** `revive_dead_anchors()` in `anchor_generator.py`. At every N steps:
1. Compute per-anchor gradient magnitudes via a separate forward pass.
2. Identify dead anchors (grad < 1e-6).
3. Reset their `anchor_queries` embedding to mean of live anchors + small noise.
4. **Critically: zero their Adam `exp_avg` and `exp_avg_sq` for that parameter.** Without this step, stale momentum from previous positions fights the revival and destabilizes training (tested: dead count spiked from 5 → 67 without the Adam reset).

**Result with revival:** 37% → 100% utilization by step 1000. 0 dead anchors from step 1500 onward.

**Paper note:** This is a paper-worthy mechanism. Ablation row: "without revival → 86% active anchors, Chamfer +X". Analogous to 3DGS densification; cite it.

**Gradient concentration insight:**
Even at 86% utilization (without revival), the gradient distribution is skewed: p50/p90 ratio is ~43x. A small minority of anchors near the high-curvature surface regions do most of the work. Revival produces a more uniform distribution (p10=9.85e-5, p50=9.06e-4 after revival vs p10=0, p50=3.76e-5 without).

---

## Session 5 — Shape comparison: capacity vs convergence

**Date:** 2026-05-20

**Question:** Is `sdf_loss=0.025` at step 3000 a capacity ceiling or just slow convergence?

**Test:** 6000-step sphere run with 50-step logging. 3000-step box run.

**Sphere results:**

| Step | 5-pt smoothed SDF |
|------|-------------------|
| 1500 | 0.0524 |
| 2000 | 0.0493 |
| 2500 | 0.0381 |
| 3000 | 0.0372 |
| 4000 | 0.0232 |
| 4500 | 0.0175 |
| 5000 | 0.0231 |
| 5500 | 0.0181 |
| 6000 | 0.0152 |

Log-linear decay rate: -2.83×10⁻⁴/step. Halving time: ~2450 steps.
- Individual minimum observed: 0.0074 at step 5750
- Extrapolated to step 9000: ~0.006
- Extrapolated to step 12000: ~0.003

**Verdict: convergence-limited, not capacity-limited.** The architecture can represent a sphere to below 0.01; it needs ~5000-6000 steps with fixed LR. In Phase 1 training with cosine LR decay, convergence will be faster.

**Box (sharp geometry) results:**

SDF loss trajectory mirrors sphere. Coverage converges faster (box surface is larger fraction of bounding box volume → more queries near surface → stronger coverage gradient).

Key difference: **eikonal spikes 0.65-0.66 at steps 1400-2000**, sustained for ~600 steps. This does not occur with the sphere.

**Interpretation:** Near box corners/edges, the SDF function is C⁰ but not C¹ — the gradient direction is undefined at corners. When query points land near corners during the kNN boundary transition period, the local MLP interpolates between conflicting anchor neighborhoods, producing non-unit gradient norms. This is a fundamental limitation of kNN-weighted implicit fields on non-smooth geometry.

**Paper note:** This is the key model bias to document:
- *Smooth objects (spheres, rounded furniture)*: eikonal converges cleanly, no violations.
- *Sharp objects (boxes, table legs, shelf edges)*: sustained low-level eikonal violations in corner regions. Does not prevent correct zero-level-set (marching cubes still works), but normals near edges will be slightly off.
- Mitigation: higher `lam_eik` pushes the network to smooth corners (implicit regularization). This is a known tradeoff in neural SDFs.

**What this teaches us about the architecture:**
The architecture has a structural asymmetry: it learns smooth geometry easily and sharp geometry with effort. This is not a failure — indoor furniture is predominantly smooth (sofas, tables, lamps), and the 3D-FUTURE dataset reflects that. The box result tells us where the model will struggle: thin shelf edges, table legs, sharp cabinet corners. The mitigation is not to fix the architecture but to use the eikonal weight as a smoothness dial and document the tradeoff honestly in the ablation. A follow-up direction (post-Phase 1) is replacing kNN with a differentiable soft-kNN or a learned sparse aggregation that can propagate gradient through anchor selection — this would address the root cause rather than the symptom.

---

## Key decisions locked in

**Batch composition (Phase 1):** Class-balanced sampling over 3D-FUTURE (~17k objects). Random sampling favors chairs/sofas (~40% of dataset). Class-balanced gives equal gradient per furniture category. Curriculum learning as ablation only.

**Data source (Phase 1):** 3D-FUTURE (not Objaverse-XL). Same domain as 3D-FRONT scenes, ~17k objects, renders in one day. Objaverse added in Phase 4 for generalization, not before.

**Revival interval:** Every 500 steps. More frequent wastes compute; less frequent allows dead anchors to persist too long. After step 1500, revival revives <10 anchors per pass on smooth geometry — automatic diminishing returns.

---

## Open questions / next session

- [ ] 3D-FUTURE download + registration
- [ ] Blender headless render: 10 scene smoke test
- [ ] Phase 1 train_objects.py run on first 100 objects: does held-out sdf_loss stay close to train sdf_loss? (Overfitting check)
- [ ] How does the box eikonal violation affect marching cubes mesh quality near edges? (Visual check needed)
