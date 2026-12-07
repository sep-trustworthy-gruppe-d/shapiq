# SVARM-IQ and ViT masking benchmark

Exact reference: SLIC with 10 players, epistemic score, k-SII through order 2.
Top-5 precision is the overlap of the five largest absolute pair interactions.

## Part A: masking comparison

| Image | Masking | Runtime (s) | Epistemic values (player order) |
|---|---|---:|---|
| GoldenRetriever.jpeg | Pixel nulling | 18.950 | `[0.25665, 0.06761, 0.16956, 0.29338, 0.22154, 0.31965, 0.35026, 0.13783, 0.31325]` |
| GoldenRetriever.jpeg | Token dropping | 10.550 | `[0.30678, 0.3405, 0.21167, 0.31416, 0.3248, 0.24371, 0.34947, 0.24767, 0.24828]` |
| DogCat.jpeg | Pixel nulling | 18.883 | `[0.221, 0.26399, 0.19064, 0.27461, 0.27705, 0.23852, 0.24914, 0.30629, 0.24686]` |
| DogCat.jpeg | Token dropping | 10.419 | `[0.23253, 0.38641, 0.2941, 0.23154, 0.31051, 0.40876, 0.32211, 0.26375, 0.29183]` |
| blurryFrog.jpeg | Pixel nulling | 18.993 | `[0.18919, 0.16835, 0.18169, 0.26676, 0.24727, 0.24768, 0.24066, 0.23057, 0.18352]` |
| blurryFrog.jpeg | Token dropping | 10.509 | `[0.26702, 0.20307, 0.27147, 0.15442, 0.07025, 0.19572, 0.25228, 0.15974, 0.15057]` |
| GuitarDog.jpeg | Pixel nulling | 19.040 | `[0.26483, 0.34266, 0.22082, 0.30299, 0.34903, 0.39747, 0.38422, 0.35376, 0.25233]` |
| GuitarDog.jpeg | Token dropping | 10.550 | `[0.15798, 0.17668, 0.19039, 0.27746, 0.41352, 0.05926, 0.30039, 0.40264, 0.25639]` |

## Part B: SVARM-IQ and regression vs ExactComputer

| Image | Method | Budget | MSE | MAE | Precision@5 | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|
| GoldenRetriever.jpeg | svarm | 150 | 0.00215732 | 0.0336701 | 0.800 | 0.334 |
| GoldenRetriever.jpeg | svarm | 300 | 4.7299e-05 | 0.00475277 | 1.000 | 0.557 |
| GoldenRetriever.jpeg | svarm | 500 | 8.51763e-07 | 0.000685545 | 1.000 | 0.935 |
| GoldenRetriever.jpeg | svarm | 750 | 1.83723e-33 | 2.70485e-17 | 1.000 | 0.934 |
| GoldenRetriever.jpeg | regression | 150 | 0.00129486 | 0.0261526 | 0.200 | 0.245 |
| GoldenRetriever.jpeg | regression | 300 | 0.000128051 | 0.00861757 | 0.600 | 0.472 |
| GoldenRetriever.jpeg | regression | 500 | 2.53669e-05 | 0.0034568 | 0.800 | 0.823 |
| GoldenRetriever.jpeg | regression | 750 | 1.27468e-16 | 7.04275e-09 | 1.000 | 0.828 |
| DogCat.jpeg | svarm | 150 | 0.000565994 | 0.0192543 | 0.400 | 0.318 |
| DogCat.jpeg | svarm | 300 | 0.000152078 | 0.00983216 | 0.800 | 0.570 |
| DogCat.jpeg | svarm | 500 | 7.27724e-06 | 0.00206428 | 0.800 | 0.950 |
| DogCat.jpeg | svarm | 750 | 1.07694e-33 | 1.92988e-17 | 1.000 | 0.935 |
| DogCat.jpeg | regression | 150 | 0.00032125 | 0.0135663 | 0.400 | 0.244 |
| DogCat.jpeg | regression | 300 | 9.21383e-05 | 0.0076291 | 0.800 | 0.484 |
| DogCat.jpeg | regression | 500 | 6.05293e-06 | 0.00183711 | 0.800 | 0.846 |
| DogCat.jpeg | regression | 750 | 2.69329e-16 | 7.70495e-09 | 1.000 | 0.848 |
| blurryFrog.jpeg | svarm | 150 | 0.00234934 | 0.0360111 | 0.600 | 0.326 |
| blurryFrog.jpeg | svarm | 300 | 1.9273e-05 | 0.00337859 | 1.000 | 0.572 |
| blurryFrog.jpeg | svarm | 500 | 2.20569e-06 | 0.00112233 | 1.000 | 0.946 |
| blurryFrog.jpeg | svarm | 750 | 8.34e-34 | 1.94214e-17 | 1.000 | 0.953 |
| blurryFrog.jpeg | regression | 150 | 0.000154863 | 0.010142 | 0.800 | 0.252 |
| blurryFrog.jpeg | regression | 300 | 3.1956e-05 | 0.00454202 | 0.800 | 0.484 |
| blurryFrog.jpeg | regression | 500 | 3.14229e-06 | 0.00138209 | 1.000 | 0.875 |
| blurryFrog.jpeg | regression | 750 | 5.83683e-17 | 5.16141e-09 | 1.000 | 0.927 |
| GuitarDog.jpeg | svarm | 150 | 0.00140534 | 0.030436 | 0.600 | 0.320 |
| GuitarDog.jpeg | svarm | 300 | 0.000142433 | 0.00886009 | 0.600 | 0.580 |
| GuitarDog.jpeg | svarm | 500 | 1.81118e-05 | 0.00339382 | 1.000 | 0.969 |
| GuitarDog.jpeg | svarm | 750 | 1.38032e-33 | 2.28342e-17 | 1.000 | 0.977 |
| GuitarDog.jpeg | regression | 150 | 0.000584565 | 0.0183782 | 0.600 | 0.250 |
| GuitarDog.jpeg | regression | 300 | 0.000103478 | 0.00776526 | 0.800 | 0.496 |
| GuitarDog.jpeg | regression | 500 | 9.02223e-06 | 0.0024235 | 1.000 | 0.867 |
| GuitarDog.jpeg | regression | 750 | 4.34412e-16 | 1.22244e-08 | 1.000 | 0.856 |

## Part C: 512-coalition runtime comparison (Standard ViT)

| Image | Pixel nulling (s) | Bucketed token dropping (s) | Speedup (pixel/token) |
|---|---:|---:|---:|
| GoldenRetriever.jpeg | 18.950 | 10.550 | 1.80× |
| DogCat.jpeg | 18.883 | 10.419 | 1.81× |
| blurryFrog.jpeg | 18.993 | 10.509 | 1.81× |
| GuitarDog.jpeg | 19.040 | 10.550 | 1.80× |

## Input preprocessing and Standard ViT top-1

Images use the exact `run_demo.py` resize, `/255.0`, ImageNet mean/std normalization, and CHW layout.
| Image | Top-1 | ImageNet index | Mean confidence |
|---|---|---:|---:|
| GoldenRetriever.jpeg | golden retriever | 207 | 0.9675 |
| DogCat.jpeg | golden retriever | 207 | 0.6745 |
| blurryFrog.jpeg | nipple | 680 | 0.1499 |
| GuitarDog.jpeg | acoustic guitar | 402 | 0.5360 |

## Part D: Standard ViT vs Stage-2 Surrogate ViT

Stage-2 setup: Imagenette2-160 external training subset: 80 images (8 per class, 10 classes); 3 CUDA epochs, batch 4, RandomResizedCrop + horizontal flip, 4x4 coalition grid, AdamW lr=1e-5; all four benchmark images excluded.
Target class is the Standard ViT full-image top prediction for each image.
φ_i is an exact Shapley attribution; H_epi(x_S) is the epistemic entropy of coalition S.
Singleton H_epi values are coalition values H_epi(x_{i}), not Shapley attributions.

| Image | Model | Notion | Target class | Shapley φ_i (player order) | Deletion values f(x_S) (start full image) | Singleton coalition values |
|---|---|---|---:|---|---|---|
| GoldenRetriever.jpeg | Standard ViT | target_probability | 207 | `[0.11805, 0.2047, 0.05708, 0.09496, 0.09238, 0.08059, 0.0317, 0.09721, 0.18121]` | `[0.95873, 0.94358, 0.92333, 0.88201, 0.84033, 0.69947, 0.09539, 0.02885, 0.00092, 0.00084]` | `[0.06863, 0.13769, 0.01074, 0.17619, 0.08286, 0.0013, 0.00092, 0.00777, 0.135]` |
| GoldenRetriever.jpeg | Standard ViT | epistemic | 207 | `[-0.00186, -0.02567, -0.01414, 0.00672, 0.0042, -0.00131, 0.03275, -0.0044, -0.02723]` | `[0.01772, 0.01539, 0.00969, 0.03669, 0.05069, 0.06031, 0.10528, 0.10096, 0.24371, 0.04866]` | `[0.30678, 0.3405, 0.21167, 0.31416, 0.3248, 0.24371, 0.34947, 0.24767, 0.24828]` |
| GoldenRetriever.jpeg | Stage-2 Surrogate ViT | target_probability | 207 | `[0.1169, 0.20555, 0.05361, 0.09417, 0.09227, 0.07829, 0.03776, 0.09779, 0.18139]` | `[0.95862, 0.95662, 0.93784, 0.93387, 0.82155, 0.70784, 0.12204, 0.0248, 0.00059, 0.00089]` | `[0.06402, 0.1614, 0.00877, 0.17729, 0.10031, 0.00046, 0.00059, 0.02177, 0.14376]` |
| GoldenRetriever.jpeg | Stage-2 Surrogate ViT | epistemic | 207 | `[-0.00711, -0.03897, -0.0173, 0.00993, 0.00524, -0.00093, 0.02712, 0.00175, -0.0109]` | `[0.02093, 0.01608, 0.01408, 0.03336, 0.04456, 0.04325, 0.05893, 0.16117, 0.27102, 0.05212]` | `[0.29505, 0.20923, 0.16981, 0.32779, 0.33251, 0.27102, 0.33097, 0.28554, 0.38186]` |
| DogCat.jpeg | Standard ViT | target_probability | 207 | `[0.08825, 0.482, -0.08391, 0.08499, 0.03149, -0.02681, 0.10704, 0.04806, -0.05045]` | `[0.68151, 0.08001, 0.03074, 0.01328, 0.01189, 0.1438, 0.16711, 0.00201, 1e-05, 0.00085]` | `[0.00392, 0.00649, 3e-05, 0.05084, 9e-05, 1e-05, 0.07908, 0.00054, 2e-05]` |
| DogCat.jpeg | Standard ViT | epistemic | 207 | `[-0.01074, -0.05558, 0.0376, -0.015, 0.025, 0.05643, -0.02218, 0.00054, 0.04669]` | `[0.12109, 0.1424, 0.20675, 0.21798, 0.17418, 0.21791, 0.20925, 0.29092, 0.26375, 0.05833]` | `[0.23253, 0.38641, 0.2941, 0.23154, 0.31051, 0.40876, 0.32211, 0.26375, 0.29183]` |
| DogCat.jpeg | Stage-2 Surrogate ViT | target_probability | 207 | `[0.07389, 0.48361, -0.09106, 0.08541, 0.02836, -0.03084, 0.09968, 0.03838, -0.0488]` | `[0.63945, 0.06811, 0.03848, 0.23893, 0.27061, 0.09856, 0.13949, 0.00211, 0.0001, 0.00082]` | `[0.00487, 0.0081, 5e-05, 0.04529, 0.0001, 1e-05, 0.04093, 0.00049, 2e-05]` |
| DogCat.jpeg | Stage-2 Surrogate ViT | epistemic | 207 | `[0.00435, -0.04874, 0.05046, -0.00732, 0.0309, 0.06028, 0.00287, 0.00917, 0.04891]` | `[0.20137, 0.12271, 0.12535, 0.04717, 0.18454, 0.24432, 0.2619, 0.32069, 0.28287, 0.05049]` | `[0.25508, 0.37403, 0.28462, 0.24857, 0.31633, 0.31478, 0.28287, 0.25883, 0.2991]` |
| blurryFrog.jpeg | Standard ViT | target_probability | 680 | `[-0.00515, -0.04045, 0.01867, 0.02187, -0.00894, -0.0058, 0.10466, 0.04735, 0.02669]` | `[0.16072, 0.05753, 0.0088, 0.03054, 0.01033, 0.00957, 0.00422, 0.00234, 0.00178, 0.00183]` | `[0.00178, 0.00151, 0.00144, 0.00016, 0.00091, 0.00214, 0.01117, 0.00048, 0.00232]` |
| blurryFrog.jpeg | Standard ViT | epistemic | 680 | `[0.08004, 0.05261, 0.06333, 0.07243, 0.00059, 0.0583, 0.05887, 0.02754, 0.04113]` | `[0.50586, 0.36066, 0.3376, 0.43083, 0.31658, 0.11227, 0.28601, 0.15812, 0.07025, 0.05102]` | `[0.26702, 0.20307, 0.27147, 0.15442, 0.07025, 0.19572, 0.25228, 0.15974, 0.15057]` |
| blurryFrog.jpeg | Stage-2 Surrogate ViT | target_probability | 680 | `[-0.02551, -0.04724, 0.01311, 0.01974, 0.00344, -0.00583, 0.10134, 0.05384, 0.01059]` | `[0.12534, 0.09312, 0.01262, 0.04671, 0.03443, 0.04398, 0.01254, 0.00739, 0.00078, 0.00187]` | `[0.00192, 0.00106, 0.00216, 0.00022, 0.00078, 0.00206, 0.00968, 0.00093, 0.0017]` |
| blurryFrog.jpeg | Stage-2 Surrogate ViT | epistemic | 680 | `[0.05761, 0.03799, 0.04316, 0.03034, -0.01006, 0.04078, 0.03806, 0.0105, 0.03623]` | `[0.33518, 0.34831, 0.40922, 0.34971, 0.33509, 0.36074, 0.31005, 0.15057, 0.07541, 0.05055]` | `[0.21659, 0.21056, 0.27486, 0.09566, 0.07541, 0.22837, 0.26528, 0.16041, 0.14499]` |
| GuitarDog.jpeg | Standard ViT | target_probability | 402 | `[0.09791, -0.03126, -0.03403, 0.1513, 0.16504, 0.03325, 0.05708, 0.05477, 0.03923]` | `[0.53431, 0.48546, 0.1855, 0.02996, 0.0015, 0.00055, 0.00037, 0.00184, 0.0003, 0.00101]` | `[0.00746, 0.0003, 0.00123, 0.00568, 0.00374, 2e-05, 0.00451, 0.00421, 0.00191]` |
| GuitarDog.jpeg | Standard ViT | epistemic | 402 | `[-0.03489, 0.03693, 0.02945, 0.02726, -0.02761, -0.00685, 0.01822, 0.02805, 0.02744]` | `[0.1535, 0.08108, 0.22151, 0.19966, 0.30477, 0.40381, 0.37207, 0.2192, 0.05926, 0.05552]` | `[0.15798, 0.17668, 0.19039, 0.27746, 0.41352, 0.05926, 0.30039, 0.40264, 0.25639]` |
| GuitarDog.jpeg | Stage-2 Surrogate ViT | target_probability | 402 | `[0.10683, -0.0319, -0.04575, 0.14682, 0.16514, 0.03148, 0.05948, 0.06784, 0.04338]` | `[0.54443, 0.49885, 0.12855, 0.02938, 0.0109, 0.0008, 0.00411, 0.00152, 4e-05, 0.00111]` | `[0.00791, 0.00077, 0.00146, 0.0057, 0.00361, 4e-05, 0.00295, 0.00159, 0.00422]` |
| GuitarDog.jpeg | Stage-2 Surrogate ViT | epistemic | 402 | `[-0.02662, 0.03899, 0.04227, 0.03007, -0.02957, 0.01357, 0.0229, 0.02789, 0.01925]` | `[0.18997, 0.13164, 0.09991, 0.1079, 0.43502, 0.37751, 0.20693, 0.39231, 0.08689, 0.05123]` | `[0.16282, 0.21337, 0.18058, 0.28867, 0.45468, 0.08689, 0.29255, 0.38847, 0.30492]` |

New overview figure: `surrogate_and_batching_comparison.png`.
