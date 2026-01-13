"""
demo.py

Minimal runnable demo for CTS.py.

Supports:
1) Synthetic demo (default): generates simple GT/pred masks with a hole + boundary noise.
2) File-based demo: load GT and prediction masks from image files (PNG/JPG).
   - Assumes crack pixels are non-zero (or white) and background is zero (black).
   - Automatically binarizes using a threshold.

Examples:
  # Synthetic example (creates visuals in ./demo_out)
  python demo.py --mode synthetic --out_dir ./demo_out --prefix demo

  # File-based example
  python demo.py --mode files --gt path/to/gt.png --pred path/to/pred.png --out_dir ./demo_out --prefix sample1

Notes:
- Expects CTS.py to be in the same directory or importable as a module.
- Requires: torch, pillow, scikit-image
"""

import argparse
from pathlib import Path

import torch
from PIL import Image

# Import from CTS.py (same folder)
from CTS import CTSConfig, compute_cts


def load_mask_image(path: str, threshold: int = 128) -> torch.Tensor:
    """
    Load an image and convert to a binary mask tensor [H,W] (bool).
    Any pixel intensity >= threshold is treated as crack.
    """
    img = Image.open(path).convert("L")
    x = torch.from_numpy(__import__("numpy").array(img)).to(torch.uint8)
    mask = (x >= threshold).to(torch.bool)
    return mask


def make_synthetic(H: int = 256, W: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Create a toy GT and prediction:
    - GT: a vertical crack + a diagonal branch
    - Pred: similar but with a hole and boundary noise (spur tendency)
    """
    gt = torch.zeros((H, W), dtype=torch.bool)
    pred = torch.zeros((H, W), dtype=torch.bool)

    # GT: vertical segment (thicker) + diagonal branch
    gt[40:220, 120:126] = True
    for t in range(60):
        r = 80 + t
        c = 126 + t // 2
        if 0 <= r < H and 0 <= c < W:
            gt[r:r+2, c:c+2] = True

    # Pred: slightly shifted + thickness variation
    pred[42:220, 122:128] = True
    for t in range(60):
        r = 82 + t
        c = 128 + t // 2
        if 0 <= r < H and 0 <= c < W:
            pred[r:r+2, c:c+2] = True

    # Add an internal hole (small)
    pred[120:128, 124:127] = False

    # Add boundary noise that can cause skeleton spurs
    pred[100, 128] = True
    pred[101, 129] = True
    pred[102, 129] = True

    return gt, pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "files"], default="synthetic")
    ap.add_argument("--gt", type=str, default=None, help="GT mask image path (for --mode files)")
    ap.add_argument("--pred", type=str, default=None, help="Prediction mask image path (for --mode files)")
    ap.add_argument("--threshold", type=int, default=128, help="Binarization threshold for image loading")
    ap.add_argument("--out_dir", type=str, default="./demo_out")
    ap.add_argument("--prefix", type=str, default="demo")

    # CTS settings
    ap.add_argument("--buffer_radius", type=int, default=10, help="Paper uses 10 px")
    ap.add_argument("--overlap_thresh", type=float, default=0.5, help="Paper uses 0.5")
    ap.add_argument("--connectivity", type=int, default=2, help="2 = 8-neighborhood (skimage)")

    # Extensions
    ap.add_argument("--max_hole_area", type=int, default=0, help="0 disables hole filling")
    ap.add_argument("--morph_mode", choices=["raw", "open", "close"], default="raw")
    ap.add_argument("--morph_radius", type=int, default=0, help="0 disables morphology")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "synthetic":
        gt, pred = make_synthetic()
    else:
        if args.gt is None or args.pred is None:
            raise SystemExit("For --mode files, you must provide --gt and --pred.")
        gt = load_mask_image(args.gt, threshold=args.threshold)
        pred = load_mask_image(args.pred, threshold=args.threshold)

    cfg = CTSConfig(
        buffer_radius=args.buffer_radius,
        overlap_thresh=args.overlap_thresh,
        connectivity=args.connectivity,
        max_hole_area=args.max_hole_area,
        morph_mode=args.morph_mode,
        morph_radius=args.morph_radius,
        save_visuals=True,
        save_dir=str(out_dir),
        save_prefix=args.prefix,
    )

    res = compute_cts(gt, pred, cfg)
    print("=== CTS Result ===")
    print(f"PCS: {res['PCS']:.6f}")
    print(f"RCS: {res['RCS']:.6f}")
    print(f"CTS: {res['CTS']:.6f}")

    if "paths" in res:
        print("\nSaved visuals:")
        for k, v in res["paths"].items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
