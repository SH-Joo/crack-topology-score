
"""
CTS.py

Crack Topology Score (CTS) implementation (PyTorch-centric) with optional:
- Hole filling with maximum allowed hole area (default: 0 = disabled)
- Pre-skeleton morphology smoothing: raw / open / close
- Visualization saving for corrected inputs (pred, GT) with color-coded edits

Color legend for saved visualization images:
- Background: black
- Final crack pixels (kept from original or after corrections): white
- Filled holes (added by hole fill and kept in final): green
- Edge-filled / morph-added pixels (added by morphology and kept in final): blue
- Deleted pixels (present before morphology but removed by morphology): red

Notes:
- Skeletonization uses a Zhang–Suen thinning implementation in torch (iterative; best on CPU for large images).
- Segment fragmentation uses connected components labeling (requires scikit-image). You can replace
  `connected_components()` with a torch-only alternative if needed.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Literal, Any
import os

import torch
import torch.nn.functional as F

try:
    import numpy as np
    from skimage.measure import label as sk_label
except Exception:
    np = None
    sk_label = None

try:
    from PIL import Image
except Exception as e:
    raise RuntimeError("PIL (Pillow) is required for visualization saving.") from e


MorphMode = Literal["raw", "open", "close"]


# =========================
# Config
# =========================
@dataclass
class CTSConfig:
    # Paper-like tolerance buffer radius (pixels). Adjust to match the paper setting you choose.
    buffer_radius: int = 10
    overlap_thresh: float = 0.5

    # Connected components connectivity: 1 => 4-neighborhood, 2 => 8-neighborhood (skimage convention)
    connectivity: int = 2

    # Hole filling (Option 1)
    # max_hole_area == 0 => disabled. Otherwise fill holes with area <= max_hole_area.
    max_hole_area: int = 0
    fill_holes_max_iters: int = 200  # safety cap for iterative flood-fill

    # Pre-skeleton smoothing (Option 2 replacement)
    morph_mode: MorphMode = "raw"     # "raw" | "open" | "close"
    morph_radius: int = 0             # 0 disables morphology

    # Skeletonization
    thinning_max_iters: int = 200

    # Visualization
    save_visuals: bool = False
    save_dir: str = "./cts_visuals"
    save_prefix: str = "sample"


# =========================
# Shape helpers
# =========================
def _to_bool(x: torch.Tensor) -> torch.Tensor:
    return (x > 0).to(torch.bool)

def _ensure_hw(x: torch.Tensor) -> torch.Tensor:
    """
    Accept [H,W], [1,H,W], [B,1,H,W] (B==1) and return [H,W].
    """
    if x.dim() == 4:
        if not (x.size(0) == 1 and x.size(1) == 1):
            raise ValueError(f"Expected [1,1,H,W], got {tuple(x.shape)}")
        return x[0, 0]
    if x.dim() == 3:
        if x.size(0) != 1:
            raise ValueError(f"Expected [1,H,W], got {tuple(x.shape)}")
        return x[0]
    if x.dim() == 2:
        return x
    raise ValueError(f"Unsupported shape: {tuple(x.shape)}")


# =========================
# Morphology (Torch)
# =========================
def binary_dilate(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    k = 2 * radius + 1
    x = mask.float()[None, None]  # [1,1,H,W]
    y = F.max_pool2d(x, kernel_size=k, stride=1, padding=radius)
    return (y[0, 0] > 0)

def binary_erode(mask: torch.Tensor, radius: int) -> torch.Tensor:
    if radius <= 0:
        return mask
    inv = ~mask
    return ~binary_dilate(inv, radius)

def binary_open(mask: torch.Tensor, radius: int) -> torch.Tensor:
    return binary_dilate(binary_erode(mask, radius), radius)

def binary_close(mask: torch.Tensor, radius: int) -> torch.Tensor:
    return binary_erode(binary_dilate(mask, radius), radius)


# =========================
# Hole filling (Flood-fill in inverse space)
# =========================
def _extract_holes(mask: torch.Tensor, max_iters: int = 200) -> torch.Tensor:
    """
    Return a boolean mask of holes (internal background components not connected to border).
    """
    mask = _to_bool(mask)
    inv = ~mask  # True where background/holes

    # Seed: inv pixels on the border
    seed = torch.zeros_like(inv)
    seed[0, :]  = inv[0, :]
    seed[-1, :] = inv[-1, :]
    seed[:, 0]  = inv[:, 0]
    seed[:, -1] = inv[:, -1]

    cur = seed
    for _ in range(max_iters):
        nxt = binary_dilate(cur, 1) & inv
        if torch.equal(nxt, cur):
            break
        cur = nxt

    # cur = background connected to border in inv-space
    holes = inv & (~cur)
    return holes

def fill_holes_limited(mask: torch.Tensor, max_hole_area: int, max_iters: int = 200) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Fill internal holes up to max_hole_area (in pixels).
    Returns:
      filled_mask, filled_holes_mask (pixels that were added due to hole fill and kept)
    If max_hole_area <= 0: returns original mask and empty additions.
    """
    mask = _to_bool(mask)
    if max_hole_area <= 0:
        return mask, torch.zeros_like(mask, dtype=torch.bool)

    holes = _extract_holes(mask, max_iters=max_iters)
    if holes.sum() == 0:
        return mask, torch.zeros_like(mask, dtype=torch.bool)

    # Label holes and fill only small ones
    if sk_label is None or np is None:
        raise RuntimeError("scikit-image is required for area-limited hole filling (connected components on holes).")

    holes_np = holes.detach().cpu().numpy().astype(np.uint8)
    hlab = sk_label(holes_np, connectivity=2)  # holes can connect diagonally
    hlab_t = torch.from_numpy(hlab).to(mask.device).long()
    K = int(hlab.max())
    if K == 0:
        return mask, torch.zeros_like(mask, dtype=torch.bool)

    counts = torch.bincount(hlab_t.view(-1), minlength=K+1).long()
    add = torch.zeros_like(mask, dtype=torch.bool)
    for k in range(1, K+1):
        if int(counts[k].item()) <= int(max_hole_area):
            add |= (hlab_t == k)

    filled = mask | add
    return filled, add


# =========================
# Skeletonization (Zhang–Suen thinning) - Torch
# =========================
def zhang_suen_thinning(mask: torch.Tensor, max_iters: int = 200) -> torch.Tensor:
    img = _to_bool(mask).clone()

    def neighbors(x: torch.Tensor):
        x = x.float()[None, None]  # [1,1,H,W]
        xp = F.pad(x, (1,1,1,1), mode="constant", value=0)[0,0].bool()
        P2 = xp[:-2, 1:-1]
        P3 = xp[:-2, 2:]
        P4 = xp[1:-1, 2:]
        P5 = xp[2:, 2:]
        P6 = xp[2:, 1:-1]
        P7 = xp[2:, :-2]
        P8 = xp[1:-1, :-2]
        P9 = xp[:-2, :-2]
        return P2,P3,P4,P5,P6,P7,P8,P9

    def transitions(P2,P3,P4,P5,P6,P7,P8,P9):
        seq = [P2,P3,P4,P5,P6,P7,P8,P9,P2]
        t = torch.zeros_like(P2, dtype=torch.int32)
        for a,b in zip(seq[:-1], seq[1:]):
            t += ((~a) & b).to(torch.int32)
        return t

    for _ in range(max_iters):
        changed = False

        P2,P3,P4,P5,P6,P7,P8,P9 = neighbors(img)
        N = (P2+P3+P4+P5+P6+P7+P8+P9).to(torch.int32)
        T = transitions(P2,P3,P4,P5,P6,P7,P8,P9)

        m1 = (img &
              (N >= 2) & (N <= 6) &
              (T == 1) &
              (~(P2 & P4 & P6)) &
              (~(P4 & P6 & P8)))
        if m1.any():
            img = img & (~m1)
            changed = True

        P2,P3,P4,P5,P6,P7,P8,P9 = neighbors(img)
        N = (P2+P3+P4+P5+P6+P7+P8+P9).to(torch.int32)
        T = transitions(P2,P3,P4,P5,P6,P7,P8,P9)

        m2 = (img &
              (N >= 2) & (N <= 6) &
              (T == 1) &
              (~(P2 & P4 & P8)) &
              (~(P2 & P6 & P8)))
        if m2.any():
            img = img & (~m2)
            changed = True

        if not changed:
            break

    return img


# =========================
# Connected Components (Segments)
# =========================
def connected_components(mask: torch.Tensor, connectivity: int = 2) -> Tuple[torch.Tensor, int]:
    """
    Returns:
      labels: int64 [H,W], background=0, segments=1..K
      K: number of segments
    """
    if sk_label is None or np is None:
        raise RuntimeError("scikit-image is required for connected components labeling.")
    m = _to_bool(mask).detach().cpu().numpy().astype(np.uint8)
    labels = sk_label(m, connectivity=int(connectivity))
    labels_t = torch.from_numpy(labels).to(mask.device).long()
    return labels_t, int(labels.max())

def segment_lengths(labels: torch.Tensor, K: int) -> torch.Tensor:
    flat = labels.view(-1)
    counts = torch.bincount(flat, minlength=K+1).float()
    return counts[1:]


# =========================
# Overlap measures (buffered)
# =========================
def buffered_overlap_ratio(seg: torch.Tensor, other: torch.Tensor, radius: int) -> torch.Tensor:
    """
    ratio = |seg ∩ buffer(other)| / |seg|
    """
    seg = _to_bool(seg)
    other = _to_bool(other)
    denom = seg.sum().float()
    if denom.item() == 0:
        return torch.tensor(0.0, device=seg.device)
    buf = binary_dilate(other, radius)
    inter = (seg & buf).sum().float()
    return inter / denom


# =========================
# PCS / RCS scoring
# =========================
def compute_segment_score(
    base_labels: torch.Tensor, base_K: int, base_lengths: torch.Tensor,
    ref_labels: torch.Tensor,  ref_K: int,
    cfg: CTSConfig
) -> float:
    """
    Generic routine for PCS and RCS, following the paper's "List A" / merge / thresholding scheme.
    """
    device = base_labels.device
    if base_K == 0:
        return 0.0

    total_len = base_lengths.sum().clamp_min(1.0)
    weights = base_lengths / total_len

    success = torch.zeros((base_K,), dtype=torch.bool, device=device)

    for i in range(1, base_K + 1):
        base_seg = (base_labels == i)
        if base_seg.sum() == 0:
            continue

        keep = []
        for j in range(1, ref_K + 1):
            ref_seg = (ref_labels == j)
            if ref_seg.sum() == 0:
                continue

            cor_ij = buffered_overlap_ratio(base_seg, ref_seg, cfg.buffer_radius)
            com_ij = buffered_overlap_ratio(ref_seg, base_seg, cfg.buffer_radius)

            if (cor_ij > cfg.overlap_thresh) or (com_ij > cfg.overlap_thresh):
                keep.append(j)

        if not keep:
            continue

        merged_ref = torch.zeros_like(base_seg)
        for j in keep:
            merged_ref |= (ref_labels == j)

        final_cor = buffered_overlap_ratio(base_seg, merged_ref, cfg.buffer_radius)
        if final_cor > cfg.overlap_thresh:
            success[i-1] = True

    return float(weights[success].sum().item())


# =========================
# Preprocess + change masks (for visualization)
# =========================
def preprocess_mask(
    raw: torch.Tensor,
    cfg: CTSConfig
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    Apply:
      1) limited hole fill
      2) optional morphology (raw/open/close) before skeletonization

    Returns:
      final_mask (bool),
      info dict with:
        - raw
        - after_hole
        - final
        - hole_added (bool)
        - morph_added (bool)
        - morph_removed (bool)
    """
    raw_b = _to_bool(raw)
    after_hole, hole_added = fill_holes_limited(
        raw_b,
        max_hole_area=int(cfg.max_hole_area),
        max_iters=int(cfg.fill_holes_max_iters)
    )

    # Morphology
    final = after_hole
    if int(cfg.morph_radius) > 0 and cfg.morph_mode != "raw":
        r = int(cfg.morph_radius)
        if cfg.morph_mode == "open":
            final = binary_open(after_hole, r)
        elif cfg.morph_mode == "close":
            final = binary_close(after_hole, r)
        else:
            raise ValueError(f"Unsupported morph_mode: {cfg.morph_mode}")

    morph_added = final & (~after_hole)
    morph_removed = after_hole & (~final)

    # Only holes that survive into final (otherwise they'll be shown as removed/red)
    hole_added_kept = hole_added & final

    info = {
        "raw": raw_b,
        "after_hole": after_hole,
        "final": final,
        "hole_added": hole_added_kept,
        "morph_added": morph_added,
        "morph_removed": morph_removed,
    }
    return final, info


# =========================
# Visualization (save PNG)
# =========================
def _colorize_changes(info: Dict[str, torch.Tensor]) -> torch.Tensor:
    """
    Produce an RGB image tensor [H,W,3] uint8 according to legend.
    Priority:
      1) deleted (red)
      2) hole added (green)
      3) morph added (blue)
      4) final crack (white)
      5) background (black)
    """
    final = info["final"]
    hole_added = info["hole_added"]
    morph_added = info["morph_added"]
    morph_removed = info["morph_removed"]

    H, W = final.shape
    img = torch.zeros((H, W, 3), dtype=torch.uint8, device=final.device)

    # White for final crack
    img[final] = torch.tensor([255, 255, 255], dtype=torch.uint8, device=final.device)
    # Blue for morph-added
    img[morph_added] = torch.tensor([0, 0, 255], dtype=torch.uint8, device=final.device)
    # Green for hole fill (kept)
    img[hole_added] = torch.tensor([0, 255, 0], dtype=torch.uint8, device=final.device)
    # Red for removed pixels (highest priority)
    img[morph_removed] = torch.tensor([255, 0, 0], dtype=torch.uint8, device=final.device)

    return img

def save_visual(image_rgb_uint8: torch.Tensor, path: str) -> None:
    """
    Save [H,W,3] uint8 tensor as PNG.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = image_rgb_uint8.detach().cpu().numpy()
    Image.fromarray(arr, mode="RGB").save(path)


# =========================
# Main CTS
# =========================
@torch.no_grad()
def compute_cts(
    gt_mask: torch.Tensor,
    pr_mask: torch.Tensor,
    cfg: Optional[CTSConfig] = None
) -> Dict[str, Any]:
    """
    Compute CTS and optionally save visualization images.

    Inputs:
      gt_mask, pr_mask: [H,W] or [1,H,W] or [1,1,H,W], binary-ish tensors.

    Returns dict:
      {
        "PCS": float,
        "RCS": float,
        "CTS": float,
        "paths": { ... }   # only if cfg.save_visuals True
      }
    """
    if cfg is None:
        cfg = CTSConfig()

    gt = _ensure_hw(gt_mask)
    pr = _ensure_hw(pr_mask)

    gt = _to_bool(gt)
    pr = _to_bool(pr)

    # Preprocess + track edits for visualization
    gt_final, gt_info = preprocess_mask(gt, cfg)
    pr_final, pr_info = preprocess_mask(pr, cfg)

    # Skeletonize
    gt_s = zhang_suen_thinning(gt_final, max_iters=int(cfg.thinning_max_iters))
    pr_s = zhang_suen_thinning(pr_final, max_iters=int(cfg.thinning_max_iters))

    # Fragmentation into segments
    gt_lab, gt_K = connected_components(gt_s, connectivity=int(cfg.connectivity))
    pr_lab, pr_K = connected_components(pr_s, connectivity=int(cfg.connectivity))

    gt_len = segment_lengths(gt_lab, gt_K) if gt_K > 0 else torch.zeros((0,), device=gt.device)
    pr_len = segment_lengths(pr_lab, pr_K) if pr_K > 0 else torch.zeros((0,), device=gt.device)

    # PCS / RCS
    PCS = 0.0
    RCS = 0.0
    if pr_K > 0 and gt_K > 0:
        PCS = compute_segment_score(pr_lab, pr_K, pr_len, gt_lab, gt_K, cfg)
        RCS = compute_segment_score(gt_lab, gt_K, gt_len, pr_lab, pr_K, cfg)

    CTS = (2.0 * PCS * RCS / (PCS + RCS)) if (PCS + RCS) > 0 else 0.0

    out: Dict[str, Any] = {"PCS": float(PCS), "RCS": float(RCS), "CTS": float(CTS)}

    # Save visuals if requested
    if bool(cfg.save_visuals):
        os.makedirs(cfg.save_dir, exist_ok=True)

        gt_vis = _colorize_changes(gt_info)
        pr_vis = _colorize_changes(pr_info)

        gt_path = os.path.join(cfg.save_dir, f"{cfg.save_prefix}_gt_corrected.png")
        pr_path = os.path.join(cfg.save_dir, f"{cfg.save_prefix}_pred_corrected.png")

        save_visual(gt_vis, gt_path)
        save_visual(pr_vis, pr_path)

        # Also save final BW masks for sanity
        def _save_bw(mask_bool: torch.Tensor, p: str):
            bw = (mask_bool.to(torch.uint8) * 255).detach().cpu().numpy()
            Image.fromarray(bw, mode="L").save(p)

        gt_bw_path = os.path.join(cfg.save_dir, f"{cfg.save_prefix}_gt_final_bw.png")
        pr_bw_path = os.path.join(cfg.save_dir, f"{cfg.save_prefix}_pred_final_bw.png")
        _save_bw(gt_final, gt_bw_path)
        _save_bw(pr_final, pr_bw_path)

        out["paths"] = {
            "gt_corrected_rgb": gt_path,
            "pred_corrected_rgb": pr_path,
            "gt_final_bw": gt_bw_path,
            "pred_final_bw": pr_bw_path,
        }

    return out


if __name__ == "__main__":
    # Minimal dummy test
    H, W = 128, 128
    gt = torch.zeros((H, W))
    pr = torch.zeros((H, W))

    gt[30:90, 60:68] = 1
    pr[30:90, 60:68] = 1

    # Hole inside pred
    pr[50:55, 62:65] = 0
    # Noisy boundary (simulate spur tendency)
    pr[40, 68] = 1
    pr[41, 69] = 1

    cfg = CTSConfig(
        buffer_radius=10,
        max_hole_area=100,     # fill small holes
        morph_mode="open",     # smooth boundary noise before thinning
        morph_radius=1,
        save_visuals=True,
        save_dir="./cts_visuals",
        save_prefix="demo",
    )
    res = compute_cts(gt, pr, cfg)
    print(res)
