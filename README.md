# Crack Topology Score (CTS) — PyTorch Implementation

**Official implementation of the CTS metric for crack segmentation**, based on:

> \*Evaluating Road Crack Segmentation Performance in Participatory Sensing\*  
> DOI: https://ascelibrary.org/doi/abs/10.1061/JCCEE5.CPENG-6011

This repository provides:

* **Faithful reproduction of the CTS metric** exactly as defined in the paper.
* **Optional extensions** designed for practical deep learning predictions:

  * Hole filling
  * Pre-skeleton morphological smoothing

* **Visualization utilities** to inspect how these corrections affect the evaluation.

---

## 1\. What is CTS?

Pixel-wise metrics such as IoU or F1-score are sensitive to crack thickness and minor boundary errors.
However, for crack inspection, the **topological structure**—connectivity and continuity—is often more important.

**Crack Topology Score (CTS)** was proposed to explicitly evaluate this aspect by:

1. Skeletonizing crack masks (Zhang–Suen thinning)
2. Decomposing skeletons into crack segments
3. Measuring buffered overlap between predicted and GT segments
4. Computing:

   * PCS (Precision of Crack Segments)
   * RCS (Recall of Crack Segments)
   * CTS (harmonic mean of PCS and RCS)

---

## 2\. Philosophy of This Implementation

The original CTS formulation assumes *ideal binary crack masks*.  
In practice, deep learning predictions often include:

* Small internal holes inside cracks
* Irregular boundaries that produce spurious skeleton branches

Although these are **not true topological errors**, they can significantly degrade CTS.

To remain consistent with the **topology-centric and tolerant philosophy** of CTS, this repository includes
**optional preprocessing steps** that correct such minor artifacts *before skeletonization*.

All extensions are **disabled by default** to ensure strict reproducibility of the original paper.

---

## 3\. Features

* Complete CTS pipeline (PCS / RCS / CTS)
* Zhang–Suen skeletonization
* Segment-level buffered overlap (buffer = 10 px as in the paper)
* Optional hole filling with area constraints
* Optional pre-skeleton morphological smoothing
* Color-coded visualization of corrections

---

## 4\. Installation

```bash
git clone https://github.com/<your-org>/cts-pytorch.git
cd cts-pytorch
pip install -r requirements.txt
```

**Requirements**

* Python 3.8+
* PyTorch
* scikit-image
* Pillow

---

## 5\. Quick Start

```python
import torch
from CTS import CTSConfig, compute\_cts

gt\_mask = torch.from\_numpy(...)    # binary GT mask (H, W)
pred\_mask = torch.from\_numpy(...)  # binary prediction mask

cfg = CTSConfig(
    buffer\_radius=10,
    max\_hole\_area=80,
    morph\_mode="open",
    morph\_radius=1,
    save\_visuals=True,
    save\_dir="./visuals",
    save\_prefix="example"
)

result = compute\_cts(gt\_mask, pred\_mask, cfg)
print(result)
```

---

## 6\. Configuration Options

| Parameter | Description |
|----------|-------------|
| buffer\_radius | Buffer width for segment matching (paper: 10 px) |
| overlap\_thresh | Segment overlap threshold (default: 0.5) |
| max\_hole\_area | Max hole area to fill (0 = disabled) |
| morph\_mode | raw / open / close |
| morph\_radius | Morphological radius (0 = disabled) |
| save\_visuals | Save visualization images |
| save\_dir | Output directory |
| save\_prefix | File name prefix |

---

## 7\. Visualization Legend

| Color | Meaning |
|------|--------|
| Black | Background |
| White | Final crack pixels |
| Green | Filled hole pixels |
| Blue | Morphology-added pixels |
| Red | Morphology-removed pixels |

---

## 8\. Reproducing the Original CTS (Paper Setting)

```python
cfg = CTSConfig(
    buffer\_radius=10,
    overlap\_thresh=0.5,
    max\_hole\_area=0,
    morph\_mode="raw",
    morph\_radius=0
)
```

---

## 9\. Citation

Original paper:

```bibtex
@article{CTS2025,
  title={Evaluating Road Crack Segmentation Performance in Participatory Sensing},
  year={2025},
  doi={10.1061/JCCEE5.CPENG-6011}
}
```

This implementation:

```bibtex
@misc{CTS\_PyTorch,
  title={{CTS}: PyTorch Implementation with Topology-Preserving Extensions},
  year={2025},
  howpublished={\\url{https://arxiv.org/abs/<to-be-added>}}
}
```

*(ArXiv / archive link to be added)*

---



---

## 10. Demo

This repository includes a runnable demo script (`demo.py`) that demonstrates:

* How CTS is computed
* How optional corrections (hole filling, morphology) affect results
* How visualization outputs are generated

### 10.1 Synthetic Demo (Recommended First)

This mode generates a toy crack example with:

* An internal hole
* Boundary noise that can induce skeleton spurs

```bash
python demo.py --mode synthetic --out\_dir ./demo\_out --prefix demo
```

This will:

* Compute PCS / RCS / CTS
* Save color-coded visualization images in `./demo\_out/`

### 10.2 File-based Demo (Your Own Masks)

You can evaluate your own GT and prediction masks:

```bash
python demo.py \\
  --mode files \\
  --gt path/to/gt.png \\
  --pred path/to/pred.png \\
  --out\_dir ./demo\_out \\
  --prefix sample1
```

By default, images are binarized with a threshold of 128.
You can change this via:

```bash
python demo.py --mode files --gt gt.png --pred pred.png --threshold 200
```

### 10.3 Demo with Extensions Enabled

**Hole filling only**

```bash
python demo.py --mode synthetic --max\_hole\_area 80
```

**Pre-skeleton smoothing (open)**

```bash
python demo.py --mode synthetic --morph\_mode open --morph\_radius 1
```

These demos are intended to:

* Illustrate the motivation behind the extensions
* Provide transparent inspection of how minor prediction artifacts are handled
* Help users choose appropriate settings for their own datasets
#   c r a c k - t o p o l o g y - s c o r e 
 
 
