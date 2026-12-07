# Probly × shapiq: Vision-Ergebnisse

Konfiguration: vortrainierte ImageNet-Modelle, MC-Dropout T=10, p=0.3, 3×3-Grid (N=9), exaktes k-SII bis Ordnung 2 via `ExactComputer` (2^9=512 Koalitionen), Budgetobergrenze=512, Seed=42, CPU-Threads=2.

Credal-Intervalle beziehen sich auf die vorhergesagte Top-1-Klasse; Entropien sind in Nats. Die φ-Matrizen sind zeilenweise nach den neun Grid-Feldern geordnet.

## GoldenRetriever.jpeg — ViT

- Top-1: **golden retriever** (ImageNet-Index 207)
- Mittlere Konfidenz p̄: `0.939784`
- Credal-Intervall: `[0.877196, 0.982370]`; Δp: `0.105174`
- Entropie: H_total `0.447744`; H_alea `0.402848`; H_epi `0.044895`

### 1st-Order φ für `target_probability`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| +0.043054 | +0.084064 | +0.084411 |
| +0.022943 | +0.095658 | +0.015721 |
| +0.021668 | +0.065513 | -0.020106 |

### 1st-Order φ für `epistemic`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| +0.373994 | +0.316059 | +0.307527 |
| +0.146535 | +0.238040 | +0.164729 |
| +0.295984 | +0.286852 | +0.198273 |

### Top-5 Paar-Interaktionen aus k-SII (`target_probability`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (0,1) ↔ (0,2) | +0.152652 |
| (0,1) ↔ (2,1) | +0.133603 |
| (0,1) ↔ (1,1) | +0.106297 |
| (0,0) ↔ (0,1) | +0.067849 |
| (0,2) ↔ (1,1) | -0.059485 |

### Top-5 Paar-Interaktionen aus k-SII (`epistemic`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (0,1) ↔ (1,1) | -0.263346 |
| (0,1) ↔ (2,1) | -0.205716 |
| (0,1) ↔ (0,2) | -0.170793 |
| (1,1) ↔ (2,1) | -0.131096 |
| (0,0) ↔ (0,1) | -0.119199 |

### Effizienzprüfung

| Notion | Σ φ_S (S≠∅) | v(voll) − v(∅) | Absolutfehler |
|---|---:|---:|---:|
| target | +0.939050458 | +0.939050458 | 0.000e+00 |
| epistemic | -0.295910656 | -0.295910656 | 1.110e-16 |

Gemessene Laufzeit für Vorhersage und beide Erklärungen: **20.05 s**.

## GoldenRetriever.jpeg — VGG-16

- Top-1: **golden retriever** (ImageNet-Index 207)
- Mittlere Konfidenz p̄: `0.926858`
- Credal-Intervall: `[0.826735, 0.981448]`; Δp: `0.154714`
- Entropie: H_total `0.549266`; H_alea `0.527372`; H_epi `0.021895`

### 1st-Order φ für `target_probability`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| +0.033291 | +0.420618 | +0.042145 |
| +0.009002 | +0.044649 | +0.025146 |
| -0.015736 | +0.037033 | +0.046700 |

### 1st-Order φ für `epistemic`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| +0.024852 | +0.010954 | +0.025197 |
| +0.052280 | +0.065020 | +0.028030 |
| +0.015434 | +0.033685 | +0.022150 |

### Top-5 Paar-Interaktionen aus k-SII (`target_probability`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (0,0) ↔ (0,1) | +0.169596 |
| (0,1) ↔ (0,2) | +0.115850 |
| (2,0) ↔ (2,1) | +0.066654 |
| (0,1) ↔ (1,0) | +0.062205 |
| (0,1) ↔ (1,1) | +0.059685 |

### Top-5 Paar-Interaktionen aus k-SII (`epistemic`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (0,0) ↔ (0,1) | -0.034078 |
| (1,0) ↔ (1,1) | -0.033852 |
| (0,1) ↔ (0,2) | -0.028911 |
| (0,1) ↔ (1,0) | -0.027434 |
| (0,1) ↔ (1,1) | -0.026690 |

### Effizienzprüfung

| Notion | Σ φ_S (S≠∅) | v(voll) − v(∅) | Absolutfehler |
|---|---:|---:|---:|
| target | +0.926362965 | +0.926362965 | 3.331e-16 |
| epistemic | -0.014015198 | -0.014015198 | 2.602e-17 |

Gemessene Laufzeit für Vorhersage und beide Erklärungen: **35.42 s**.

## DogCat.jpeg — ViT

- Top-1: **fountain** (ImageNet-Index 562)
- Mittlere Konfidenz p̄: `0.108863`
- Credal-Intervall: `[0.010658, 0.407115]`; Δp: `0.396458`
- Entropie: H_total `5.366973`; H_alea `4.759154`; H_epi `0.607819`

### 1st-Order φ für `target_probability`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| +0.002921 | +0.016192 | +0.009248 |
| +0.006048 | +0.018108 | -0.009372 |
| -0.007670 | -0.002519 | -0.013068 |

### 1st-Order φ für `epistemic`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| +0.257455 | +0.222037 | +0.128470 |
| +0.233867 | +0.256226 | +0.157180 |
| +0.316723 | +0.417828 | +0.211234 |

### Top-5 Paar-Interaktionen aus k-SII (`target_probability`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (2,0) ↔ (2,2) | +0.023086 |
| (2,1) ↔ (2,2) | +0.021475 |
| (1,2) ↔ (2,0) | +0.017645 |
| (1,1) ↔ (2,1) | +0.015245 |
| (0,1) ↔ (0,2) | -0.013677 |

### Top-5 Paar-Interaktionen aus k-SII (`epistemic`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (1,1) ↔ (2,1) | -0.162255 |
| (2,0) ↔ (2,1) | -0.116892 |
| (1,0) ↔ (2,0) | -0.111870 |
| (1,0) ↔ (2,1) | -0.108851 |
| (0,0) ↔ (2,1) | -0.097889 |

### Effizienzprüfung

| Notion | Σ φ_S (S≠∅) | v(voll) − v(∅) | Absolutfehler |
|---|---:|---:|---:|
| target | +0.108398303 | +0.108398303 | 0.000e+00 |
| epistemic | +0.267012596 | +0.267012596 | 1.665e-16 |

Gemessene Laufzeit für Vorhersage und beide Erklärungen: **19.53 s**.

## DogCat.jpeg — VGG-16

- Top-1: **golden retriever** (ImageNet-Index 207)
- Mittlere Konfidenz p̄: `0.281666`
- Credal-Intervall: `[0.145382, 0.383428]`; Δp: `0.238047`
- Entropie: H_total `3.141149`; H_alea `3.034820`; H_epi `0.106329`

### 1st-Order φ für `target_probability`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| +0.010894 | +0.474130 | +0.008030 |
| +0.066878 | +0.123178 | +0.011102 |
| +0.001429 | +0.007679 | -0.032679 |

### 1st-Order φ für `epistemic`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| +0.028528 | +0.039433 | +0.033994 |
| +0.046192 | +0.089504 | +0.045408 |
| +0.038309 | +0.060551 | +0.028391 |

### Top-5 Paar-Interaktionen aus k-SII (`target_probability`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (0,0) ↔ (0,1) | +0.194411 |
| (0,1) ↔ (2,2) | -0.163238 |
| (0,1) ↔ (0,2) | -0.120535 |
| (1,0) ↔ (1,1) | -0.118218 |
| (0,1) ↔ (1,2) | -0.116937 |

### Top-5 Paar-Interaktionen aus k-SII (`epistemic`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (0,1) ↔ (1,1) | -0.067568 |
| (0,0) ↔ (0,1) | -0.042874 |
| (1,0) ↔ (1,1) | -0.036667 |
| (1,1) ↔ (2,1) | -0.021967 |
| (1,2) ↔ (2,2) | -0.019385 |

### Effizienzprüfung

| Notion | Σ φ_S (S≠∅) | v(voll) − v(∅) | Absolutfehler |
|---|---:|---:|---:|
| target | +0.281171415 | +0.281171415 | 5.551e-17 |
| epistemic | +0.070419073 | +0.070419073 | 0.000e+00 |

Gemessene Laufzeit für Vorhersage und beide Erklärungen: **35.51 s**.

## blurryFrog.jpeg — ViT

- Top-1: **bubble** (ImageNet-Index 971)
- Mittlere Konfidenz p̄: `0.108239`
- Credal-Intervall: `[0.001139, 0.392066]`; Δp: `0.390928`
- Entropie: H_total `5.511347`; H_alea `4.926866`; H_epi `0.584481`

### 1st-Order φ für `target_probability`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| +0.033116 | -0.005088 | +0.056013 |
| +0.016025 | -0.005689 | +0.009945 |
| +0.014730 | -0.014892 | +0.013891 |

### 1st-Order φ für `epistemic`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| +0.100860 | +0.086814 | +0.035600 |
| +0.134007 | +0.197297 | +0.171171 |
| +0.240821 | +0.219943 | +0.093522 |

### Top-5 Paar-Interaktionen aus k-SII (`target_probability`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (0,0) ↔ (0,2) | -0.034986 |
| (0,2) ↔ (2,2) | -0.025057 |
| (0,1) ↔ (1,0) | +0.019863 |
| (1,0) ↔ (1,1) | +0.019010 |
| (1,1) ↔ (2,2) | +0.017545 |

### Top-5 Paar-Interaktionen aus k-SII (`epistemic`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (0,0) ↔ (2,0) | -0.081503 |
| (1,1) ↔ (2,0) | -0.075709 |
| (0,0) ↔ (2,1) | -0.073917 |
| (1,0) ↔ (2,0) | -0.066301 |
| (0,1) ↔ (2,0) | -0.063964 |

### Effizienzprüfung

| Notion | Σ φ_S (S≠∅) | v(voll) − v(∅) | Absolutfehler |
|---|---:|---:|---:|
| target | +0.106431776 | +0.106431776 | 2.776e-17 |
| epistemic | +0.243674755 | +0.243674755 | 5.551e-17 |

Gemessene Laufzeit für Vorhersage und beide Erklärungen: **19.71 s**.

## blurryFrog.jpeg — VGG-16

- Top-1: **langur** (ImageNet-Index 374)
- Mittlere Konfidenz p̄: `0.330165`
- Credal-Intervall: `[0.227126, 0.456097]`; Δp: `0.228971`
- Entropie: H_total `3.273546`; H_alea `3.205823`; H_epi `0.067723`

### 1st-Order φ für `target_probability`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| -0.090454 | -0.066260 | -0.107819 |
| -0.101434 | -0.105133 | -0.106832 |
| -0.064902 | -0.095978 | -0.047338 |

### 1st-Order φ für `epistemic`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| +0.024024 | +0.028125 | +0.026661 |
| +0.061634 | +0.034908 | +0.033290 |
| +0.031579 | +0.047715 | +0.031572 |

### Top-5 Paar-Interaktionen aus k-SII (`target_probability`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (0,2) ↔ (1,2) | +0.063962 |
| (1,1) ↔ (2,1) | +0.050886 |
| (0,0) ↔ (1,0) | +0.049420 |
| (0,0) ↔ (0,2) | +0.044334 |
| (0,0) ↔ (1,2) | +0.041956 |

### Top-5 Paar-Interaktionen aus k-SII (`epistemic`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (2,0) ↔ (2,1) | -0.019530 |
| (2,1) ↔ (2,2) | -0.018659 |
| (1,0) ↔ (1,1) | -0.017651 |
| (0,0) ↔ (1,0) | -0.017174 |
| (1,1) ↔ (2,1) | -0.016371 |

### Effizienzprüfung

| Notion | Σ φ_S (S≠∅) | v(voll) − v(∅) | Absolutfehler |
|---|---:|---:|---:|
| target | +0.329448053 | +0.329448053 | 0.000e+00 |
| epistemic | +0.031812906 | +0.031812906 | 6.939e-18 |

Gemessene Laufzeit für Vorhersage und beide Erklärungen: **35.69 s**.

## GuitarDog.jpeg — ViT

- Top-1: **torch** (ImageNet-Index 862)
- Mittlere Konfidenz p̄: `0.236653`
- Credal-Intervall: `[0.027416, 0.562024]`; Δp: `0.534608`
- Entropie: H_total `3.846000`; H_alea `3.361757`; H_epi `0.484243`

### 1st-Order φ für `target_probability`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| -0.046519 | -0.032634 | -0.073541 |
| +0.042107 | +0.035617 | -0.053069 |
| +0.034942 | +0.080713 | -0.050461 |

### 1st-Order φ für `epistemic`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| +0.172067 | +0.271705 | +0.164927 |
| +0.235104 | +0.283194 | +0.316927 |
| +0.399498 | +0.352819 | +0.190872 |

### Top-5 Paar-Interaktionen aus k-SII (`target_probability`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (0,2) ↔ (1,0) | +0.073069 |
| (1,0) ↔ (1,1) | -0.050591 |
| (1,0) ↔ (2,1) | -0.043763 |
| (1,2) ↔ (2,2) | +0.042694 |
| (0,0) ↔ (0,2) | +0.039027 |

### Top-5 Paar-Interaktionen aus k-SII (`epistemic`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (1,0) ↔ (2,0) | -0.122330 |
| (0,1) ↔ (1,1) | -0.111829 |
| (0,1) ↔ (2,1) | -0.111052 |
| (1,1) ↔ (2,0) | -0.109665 |
| (1,2) ↔ (2,1) | -0.107512 |

### Effizienzprüfung

| Notion | Σ φ_S (S≠∅) | v(voll) − v(∅) | Absolutfehler |
|---|---:|---:|---:|
| target | +0.235849763 | +0.235849763 | 2.776e-17 |
| epistemic | +0.143436909 | +0.143436909 | 5.551e-17 |

Gemessene Laufzeit für Vorhersage und beide Erklärungen: **20.37 s**.

## GuitarDog.jpeg — VGG-16

- Top-1: **electric guitar** (ImageNet-Index 546)
- Mittlere Konfidenz p̄: `0.095318`
- Credal-Intervall: `[0.029667, 0.209967]`; Δp: `0.180300`
- Entropie: H_total `4.445139`; H_alea `4.256391`; H_epi `0.188748`

### 1st-Order φ für `target_probability`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| -0.004784 | -0.019326 | -0.015815 |
| -0.011781 | +0.051636 | -0.008916 |
| -0.015785 | -0.017435 | +0.008294 |

### 1st-Order φ für `epistemic`

| φ(row,col) | 0 | 1 | 2 |
|---:|---:|---:|---:|
| +0.003773 | -0.012424 | +0.000684 |
| +0.013085 | +0.056645 | +0.001173 |
| -0.003081 | +0.025750 | -0.001944 |

### Top-5 Paar-Interaktionen aus k-SII (`target_probability`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (0,1) ↔ (1,1) | -0.102734 |
| (1,1) ↔ (2,1) | +0.039303 |
| (1,1) ↔ (2,2) | +0.036486 |
| (1,1) ↔ (2,0) | +0.024136 |
| (1,0) ↔ (2,0) | +0.023403 |

### Top-5 Paar-Interaktionen aus k-SII (`epistemic`)

| Patchpaar (row,col) | φᵢⱼ |
|---|---:|
| (0,1) ↔ (1,1) | +0.040633 |
| (1,1) ↔ (1,2) | -0.035974 |
| (0,1) ↔ (2,1) | +0.032667 |
| (1,1) ↔ (2,1) | -0.026084 |
| (0,1) ↔ (1,2) | +0.024338 |

### Effizienzprüfung

| Notion | Σ φ_S (S≠∅) | v(voll) − v(∅) | Absolutfehler |
|---|---:|---:|---:|
| target | +0.094175094 | +0.094175094 | 1.388e-17 |
| epistemic | +0.152838230 | +0.152838230 | 0.000e+00 |

Gemessene Laufzeit für Vorhersage und beide Erklärungen: **35.73 s**.
