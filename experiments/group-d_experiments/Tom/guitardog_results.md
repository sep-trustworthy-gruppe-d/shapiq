# GuitarDog single-image analysis

Image: `GuitarDog.jpeg` only. ImageNet resize 224×224, /255, mean/std normalization, CHW.
GPU: `NVIDIA GeForce RTX 3050 Laptop GPU`. MC-Dropout samples: `4`; seed `42`.
Exact `k-SII`, `max_order=2`, 3×3=9 players, all 512 coalitions via `ExactComputer`.
Stage-2 used the existing checkpoint; no training was run.

## ViT + Probly MC-Dropout

- Top-1: **acoustic guitar** (ImageNet 402)
- Mean confidence p̄: `0.500123`; credal interval: `[0.222280, 0.788499]`; Δp: `0.566218`
- Entropies (nats): H_total `2.212531`, H_alea `1.947276`, H_epi `0.265255`

### target_probability · exact first-order Shapley φᵢ

| Patch | φᵢ |
|---|---:|
| (0,0) | -0.0023666 |
| (0,1) | -0.0459171 |
| (0,2) | -0.0682665 |
| (1,0) | -0.0073122 |
| (1,1) | +0.1413620 |
| (1,2) | +0.0362448 |
| (2,0) | -0.0717506 |
| (2,1) | +0.0764648 |
| (2,2) | -0.0425646 |

### epistemic · exact first-order Shapley φᵢ

| Patch | φᵢ |
|---|---:|
| (0,0) | -0.0064249 |
| (0,1) | -0.0086683 |
| (0,2) | -0.0604352 |
| (1,0) | +0.0652329 |
| (1,1) | -0.1001023 |
| (1,2) | +0.0049382 |
| (2,0) | +0.0632048 |
| (2,1) | +0.0557723 |
| (2,2) | +0.0204373 |

### Top-5 2-way k-SII interactions

| target_probability pair | φᵢⱼ |
|---|---:|
| (1,1) ↔ (2,1) | +0.1248614 |
| (0,1) ↔ (1,1) | -0.0805957 |
| (1,2) ↔ (2,1) | -0.0796746 |
| (1,0) ↔ (2,0) | +0.0740896 |
| (1,1) ↔ (2,0) | +0.0718320 |

| epistemic pair | φᵢⱼ |
|---|---:|
| (1,1) ↔ (2,1) | -0.0877215 |
| (1,0) ↔ (2,0) | -0.0673917 |
| (1,1) ↔ (1,2) | -0.0664031 |
| (0,0) ↔ (1,1) | +0.0530942 |
| (0,2) ↔ (1,1) | +0.0482267 |

## Direct model / masking comparisons

- VGG-16 top-1: **electric guitar** (ImageNet 546), mean confidence `0.098930`; heatmap shows exact target_probability φᵢ.
- Stage-2 target-probability φᵢ vs standard ViT: see bottom-right panel; target class held fixed at standard ViT top-1 (402).
- Standard ViT 512-coalition wall time: pixel nulling `7.515s`; bucketed token dropping `4.144s`; speedup `1.81×`.
- Total isolated analysis wall time: `50.05s`.

Saved figure: `guitardog_complete_analysis.png`.
