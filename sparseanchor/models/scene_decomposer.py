"""DETR-style scene decomposer for SparseAnchor3D.

Parses an indoor scene image into K object slots, each with a class
prediction, 3D bounding box, and soft attention mask over image patches.
Uses standard PyTorch transformer modules (no HuggingFace internals).
Supports Hungarian matching for training.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Utility: Focal Loss
# ---------------------------------------------------------------------------

def sigmoid_focal_loss(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
    reduction: str = "mean",
) -> torch.Tensor:
    """Sigmoid focal loss for classification."""
    prob = inputs.sigmoid()
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
    loss = alpha_t * (1 - p_t) ** gamma * ce_loss
    if reduction == "mean":
        return loss.mean()
    elif reduction == "sum":
        return loss.sum()
    return loss


# ---------------------------------------------------------------------------
# Hungarian matcher
# ---------------------------------------------------------------------------

def hungarian_match(
    pred_logits: torch.Tensor,      # [Q, n_classes+1]
    pred_boxes: torch.Tensor,       # [Q, 6]
    gt_classes: torch.Tensor,       # [M] int
    gt_boxes: torch.Tensor,         # [M, 6]
    n_classes: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Greedy approximate Hungarian matching (avoids scipy dependency on GPU).

    Returns indices (pred_idx, gt_idx).
    """
    try:
        from scipy.optimize import linear_sum_assignment
        _has_scipy = True
    except ImportError:
        _has_scipy = False

    Q = pred_logits.shape[0]
    M = gt_classes.shape[0]

    if M == 0:
        return torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)

    # Classification cost: -P(class)
    with torch.no_grad():
        prob = pred_logits.softmax(-1)  # [Q, C+1]
        cls_cost = -prob[:, gt_classes]  # [Q, M]

        # Box L1 cost
        box_cost = torch.cdist(pred_boxes, gt_boxes, p=1)  # [Q, M]

        cost = cls_cost + box_cost  # [Q, M]

    cost_np = cost.detach().cpu().numpy()
    if _has_scipy:
        row_ind, col_ind = linear_sum_assignment(cost_np)
        pred_idx = torch.tensor(row_ind, dtype=torch.long)
        gt_idx = torch.tensor(col_ind, dtype=torch.long)
    else:
        # Greedy fallback: iteratively pick min cost
        used_pred = set()
        used_gt = set()
        pred_idx_list: List[int] = []
        gt_idx_list: List[int] = []
        flat = cost_np.flatten().argsort()
        for idx in flat:
            r, c = divmod(int(idx), M)
            if r not in used_pred and c not in used_gt:
                pred_idx_list.append(r)
                gt_idx_list.append(c)
                used_pred.add(r)
                used_gt.add(c)
                if len(pred_idx_list) == min(Q, M):
                    break
        pred_idx = torch.tensor(pred_idx_list, dtype=torch.long)
        gt_idx = torch.tensor(gt_idx_list, dtype=torch.long)

    return pred_idx, gt_idx


# ---------------------------------------------------------------------------
# GIoU for axis-aligned 3D boxes
# ---------------------------------------------------------------------------

def giou_3d(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """Generalized IoU for axis-aligned 3D boxes (cx,cy,cz,sx,sy,sz).

    Args:
        boxes_a: [N, 6]
        boxes_b: [N, 6]

    Returns:
        giou: [N]
    """
    # Convert center+size to min/max corners
    a_min = boxes_a[:, :3] - boxes_a[:, 3:] / 2
    a_max = boxes_a[:, :3] + boxes_a[:, 3:] / 2
    b_min = boxes_b[:, :3] - boxes_b[:, 3:] / 2
    b_max = boxes_b[:, :3] + boxes_b[:, 3:] / 2

    inter_min = torch.max(a_min, b_min)
    inter_max = torch.min(a_max, b_max)
    inter_dims = (inter_max - inter_min).clamp(min=0)
    inter_vol = inter_dims.prod(dim=-1)

    vol_a = boxes_a[:, 3:].clamp(min=0).prod(dim=-1)
    vol_b = boxes_b[:, 3:].clamp(min=0).prod(dim=-1)
    union_vol = vol_a + vol_b - inter_vol + 1e-8

    iou = inter_vol / union_vol

    # Enclosing box
    enc_min = torch.min(a_min, b_min)
    enc_max = torch.max(a_max, b_max)
    enc_dims = (enc_max - enc_min).clamp(min=0)
    enc_vol = enc_dims.prod(dim=-1) + 1e-8

    giou = iou - (enc_vol - union_vol) / enc_vol
    return giou


# ---------------------------------------------------------------------------
# Decoder layer
# ---------------------------------------------------------------------------

class _DecoderLayer(nn.Module):
    """Single DETR decoder layer.

    Cross-attention: object queries attend to image features.
    Self-attention: object queries attend to each other.
    FFN.
    """

    def __init__(self, dim: int = 256, n_heads: int = 8, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        assert dim % n_heads == 0

        # Self-attention
        self.norm1 = nn.LayerNorm(dim)
        self.self_q = nn.Linear(dim, dim, bias=False)
        self.self_k = nn.Linear(dim, dim, bias=False)
        self.self_v = nn.Linear(dim, dim, bias=False)
        self.self_proj = nn.Linear(dim, dim, bias=False)

        # Cross-attention
        self.norm2 = nn.LayerNorm(dim)
        self.norm_ctx = nn.LayerNorm(dim)
        self.cross_q = nn.Linear(dim, dim, bias=False)
        self.cross_k = nn.Linear(dim, dim, bias=False)
        self.cross_v = nn.Linear(dim, dim, bias=False)
        self.cross_proj = nn.Linear(dim, dim, bias=False)

        # FFN
        hidden = int(dim * mlp_ratio)
        self.norm3 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, dim),
        )

    def _mha(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
    ) -> torch.Tensor:
        B, Nq, D = q.shape
        Nk = k.shape[1]
        q = q.reshape(B, Nq, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, Nk, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, Nk, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)
        return out.transpose(1, 2).reshape(B, Nq, D)

    def forward(
        self,
        queries: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        # Self-attention
        q_n = self.norm1(queries)
        queries = queries + self.self_proj(
            self._mha(self.self_q(q_n), self.self_k(q_n), self.self_v(q_n))
        )

        # Cross-attention
        q_n = self.norm2(queries)
        ctx_n = self.norm_ctx(context)
        queries = queries + self.cross_proj(
            self._mha(self.cross_q(q_n), self.cross_k(ctx_n), self.cross_v(ctx_n))
        )

        # FFN
        queries = queries + self.ffn(self.norm3(queries))
        return queries


# ---------------------------------------------------------------------------
# MLP helper
# ---------------------------------------------------------------------------

class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, n_layers: int = 2) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        cur = in_dim
        for _ in range(n_layers - 1):
            layers.extend([nn.Linear(cur, hidden_dim), nn.GELU()])
            cur = hidden_dim
        layers.append(nn.Linear(cur, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Scene Decomposer
# ---------------------------------------------------------------------------

class SceneDecomposer(nn.Module):
    """DETR-style scene parser.

    Takes DINOv2 patch features [B, N, 768] and produces K object slot
    predictions per image.

    Args:
        image_feat_dim: Incoming feature dimension (768).
        dim: Internal transformer dimension.
        max_objects: Number of object query slots.
        n_classes: Number of object categories (excluding "no-object").
        n_layers: Number of decoder layers.
        n_heads: Attention heads.
    """

    def __init__(
        self,
        image_feat_dim: int = 768,
        dim: int = 256,
        max_objects: int = 20,
        n_classes: int = 80,
        n_layers: int = 6,
        n_heads: int = 8,
    ) -> None:
        super().__init__()
        self.max_objects = max_objects
        self.n_classes = n_classes
        self.dim = dim

        # Project DINOv2 features
        self.feat_proj = nn.Sequential(
            nn.Linear(image_feat_dim, dim),
            nn.LayerNorm(dim),
        )

        # Learned object queries [Q, dim]
        self.object_queries = nn.Parameter(
            torch.randn(max_objects, dim) * 0.02
        )

        # Decoder
        self.decoder_layers = nn.ModuleList([
            _DecoderLayer(dim=dim, n_heads=n_heads) for _ in range(n_layers)
        ])

        # Output heads
        self.class_head = nn.Linear(dim, n_classes + 1)  # +1 for no-object

        # bbox: center (3, [-1,1]) + size (3, [0,2]) → output 6 raw logits
        self.bbox3d_head = nn.Linear(dim, 6)

        # Mask head: MLP → per-patch attention scores
        # N_patches is dynamic; we output fixed dim then project
        self.mask_mlp = _MLP(dim, dim, dim, n_layers=2)
        # Applied dynamically in forward: Linear(dim, N_patches)
        # We keep this as a linear whose out_features is set per-forward
        # Instead: dot-product between mask token and patch features
        self.mask_proj = nn.Linear(dim, dim)

        self.norm_out = nn.LayerNorm(dim)

    def forward(
        self,
        image_features: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            image_features: [B, N, 768] DINOv2 patch tokens.

        Returns:
            dict with keys:
              - pred_logits: [B, Q, n_classes+1]
              - pred_boxes: [B, Q, 6]  (center + size, sigmoid-bounded)
              - pred_masks: [B, Q, N]  soft mask over patches (sigmoid)
              - slot_features: [B, Q, dim]  raw slot embeddings for downstream
        """
        B, N, _ = image_features.shape

        context = self.feat_proj(image_features)  # [B, N, dim]

        queries = self.object_queries.unsqueeze(0).expand(B, -1, -1)  # [B, Q, dim]

        for layer in self.decoder_layers:
            queries = layer(queries, context)

        queries = self.norm_out(queries)  # [B, Q, dim]

        # Classification
        pred_logits = self.class_head(queries)  # [B, Q, C+1]

        # 3D bounding box: sigmoid → center in [-1,1] via 2*sig-1; size in [0,2] via 2*sig
        raw_box = self.bbox3d_head(queries)  # [B, Q, 6]
        center = torch.tanh(raw_box[:, :, :3])          # [-1, 1]
        size = F.softplus(raw_box[:, :, 3:]) * 0.5       # smooth [0, ∞) → typical [0,2]
        pred_boxes = torch.cat([center, size], dim=-1)   # [B, Q, 6]

        # Soft mask: dot-product attention between mask tokens and patch features
        mask_tokens = self.mask_proj(self.mask_mlp(queries))   # [B, Q, dim]
        # [B, Q, dim] x [B, dim, N] → [B, Q, N]
        attn_logits = torch.bmm(mask_tokens, context.transpose(1, 2))
        attn_logits = attn_logits / (self.dim ** 0.5)
        pred_masks = torch.sigmoid(attn_logits)   # [B, Q, N]

        return {
            "pred_logits": pred_logits,
            "pred_boxes": pred_boxes,
            "pred_masks": pred_masks,
            "slot_features": queries,
        }

    # ------------------------------------------------------------------
    # Loss computation
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        outputs: Dict[str, torch.Tensor],
        targets: List[Dict[str, torch.Tensor]],
    ) -> Dict[str, torch.Tensor]:
        """Compute Hungarian-matched DETR losses.

        Args:
            outputs: dict from forward().
            targets: list of B dicts, each with:
              - 'labels': [M] int64 class ids
              - 'boxes': [M, 6] float gt boxes
              - 'masks': [M, N] float gt binary masks (N=n_patches)

        Returns:
            dict of scalar losses: cls_loss, box_loss, giou_loss, mask_loss, total.
        """
        B = outputs["pred_logits"].shape[0]
        Q = self.max_objects
        device = outputs["pred_logits"].device

        total_cls = torch.tensor(0.0, device=device)
        total_box = torch.tensor(0.0, device=device)
        total_giou = torch.tensor(0.0, device=device)
        total_mask = torch.tensor(0.0, device=device)
        n_matched = 0

        for b in range(B):
            pred_logits_b = outputs["pred_logits"][b]   # [Q, C+1]
            pred_boxes_b = outputs["pred_boxes"][b]     # [Q, 6]
            pred_masks_b = outputs["pred_masks"][b]     # [Q, N]

            gt_labels = targets[b]["labels"].to(device)
            gt_boxes = targets[b]["boxes"].to(device)
            M = gt_labels.shape[0]

            # --- Classification loss (background for all, matched for positives) ---
            # Build full classification target: all background initially
            cls_target = torch.zeros(Q, self.n_classes + 1, device=device)
            # "no-object" is last class (index n_classes)
            cls_target[:, self.n_classes] = 1.0

            if M > 0:
                pred_idx, gt_idx = hungarian_match(
                    pred_logits_b, pred_boxes_b, gt_labels, gt_boxes, self.n_classes
                )

                if pred_idx.numel() > 0:
                    n_matched += pred_idx.numel()

                    # Matched classification targets
                    cls_target[pred_idx, self.n_classes] = 0.0
                    cls_target[pred_idx] = 0.0
                    cls_target[pred_idx, gt_labels[gt_idx]] = 1.0

                    # Box loss on matched pairs
                    box_l1 = F.l1_loss(
                        pred_boxes_b[pred_idx], gt_boxes[gt_idx], reduction="mean"
                    )
                    giou = giou_3d(pred_boxes_b[pred_idx], gt_boxes[gt_idx])
                    giou_loss_b = (1 - giou).mean()
                    total_box = total_box + box_l1
                    total_giou = total_giou + giou_loss_b

                    # Mask loss on matched pairs
                    if "masks" in targets[b]:
                        gt_masks = targets[b]["masks"].to(device)  # [M, N]
                        pred_mask_matched = pred_masks_b[pred_idx]  # [k, N]
                        gt_mask_matched = gt_masks[gt_idx]          # [k, N]
                        mask_loss_b = F.binary_cross_entropy(
                            pred_mask_matched.clamp(1e-6, 1 - 1e-6),
                            gt_mask_matched,
                            reduction="mean",
                        )
                        total_mask = total_mask + mask_loss_b

            # Focal classification loss
            cls_loss_b = sigmoid_focal_loss(pred_logits_b, cls_target, reduction="mean")
            total_cls = total_cls + cls_loss_b

        n_samples = float(B)
        losses = {
            "cls_loss": total_cls / n_samples,
            "box_loss": total_box / n_samples,
            "giou_loss": total_giou / n_samples,
            "mask_loss": total_mask / n_samples,
        }
        losses["total"] = (
            losses["cls_loss"]
            + 5.0 * losses["box_loss"]
            + 2.0 * losses["giou_loss"]
            + losses["mask_loss"]
        )
        return losses
