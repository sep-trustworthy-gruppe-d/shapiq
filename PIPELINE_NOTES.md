# Pipeline: wo was liegt

![Ablauf](PIPELINE_NOTES.svg)

---

## Wo

**[src/shapiq_games/probly_uncertainty.py](src/shapiq_games/probly_uncertainty.py)**

*Spiel:*
`MemberPredictor` [38](src/shapiq_games/probly_uncertainty.py#L38) ·
`ProblyUncertaintyGame.__init__` [73](src/shapiq_games/probly_uncertainty.py#L73) ·
`value_function` [110](src/shapiq_games/probly_uncertainty.py#L110) ·
`_uncertainty_of` [114](src/shapiq_games/probly_uncertainty.py#L114) ·
`uncertainty_from_probabilities` [127](src/shapiq_games/probly_uncertainty.py#L127) ·
`quantify` [147](src/shapiq_games/probly_uncertainty.py#L147)

*Variante A:*
`RepresenterPredictor` [180](src/shapiq_games/probly_uncertainty.py#L180) ·
`__init__` [209](src/shapiq_games/probly_uncertainty.py#L209) ·
`__call__` [254](src/shapiq_games/probly_uncertainty.py#L254) ·
Maske [270](src/shapiq_games/probly_uncertainty.py#L270) ·
`_probabilities` [277](src/shapiq_games/probly_uncertainty.py#L277) ·
`represent` [285](src/shapiq_games/probly_uncertainty.py#L285) ·
`.numpy()` [293](src/shapiq_games/probly_uncertainty.py#L293)

*Variante B:*
`ProblyViT.__init__` [321](src/shapiq_games/probly_uncertainty.py#L321) ·
`representer(…)` [358](src/shapiq_games/probly_uncertainty.py#L358) ·
`from_pretrained` [368](src/shapiq_games/probly_uncertainty.py#L368) ·
`__call__` [417](src/shapiq_games/probly_uncertainty.py#L417) ·
`_mc_dropout_copy` [429](src/shapiq_games/probly_uncertainty.py#L429) ·
`LogitsViT` [434](src/shapiq_games/probly_uncertainty.py#L434) ·
`forward` [441](src/shapiq_games/probly_uncertainty.py#L441)

**[examples/probly_uncertainty/explain_cat.py](examples/probly_uncertainty/explain_cat.py)**

`load_cat` [51](examples/probly_uncertainty/explain_cat.py#L51) ·
`build_variant_b` [59](examples/probly_uncertainty/explain_cat.py#L59) ·
`explain` [66](examples/probly_uncertainty/explain_cat.py#L66) ·
`ExactComputer(…)` [71](examples/probly_uncertainty/explain_cat.py#L71)

**[examples/probly_uncertainty/README.md](examples/probly_uncertainty/README.md)**

Variante A von Hand, Ensemble

**[src/shapiq/game.py](src/shapiq/game.py)**

`Game.__call__` [398](src/shapiq/game.py#L398) ·
`values - normalization_value` [438](src/shapiq/game.py#L438)

**[src/shapiq/game_theory/exact.py](src/shapiq/game_theory/exact.py)**

`ExactComputer.__call__` [119](src/shapiq/game_theory/exact.py#L119)

**[src/shapiq_games/vision/_regions.py](src/shapiq_games/vision/_regions.py)**

`token_players` [60](src/shapiq_games/vision/_regions.py#L60)

**.venv/Lib/site-packages/**

`probly/representer/sampler/_common.py` 63 ·
`probly/predictor/_common.py` 145 ·
`transformers/models/vit/modeling_vit.py`

---

## Wie vernetzt

**Aufbau, Weg B:**
`build_variant_b` → `ProblyViT.from_pretrained` → `ProblyViT.__init__` → `_mc_dropout_copy` → `representer(…)` → `token_players` → `RepresenterPredictor.__init__`

**Aufbau, Weg A** (README, Test `_variant_a`):
`Logits` → `method.dropout` → `representer(…)` → `token_players` → `RepresenterPredictor.__init__`

**Spiel:**
`explain` → `ProblyUncertaintyGame.__init__` → `MemberPredictor` (= `ProblyViT` oder `RepresenterPredictor`)

**Hin:**
`ExactComputer` → `Game.__call__` → `value_function` → `_uncertainty_of` → `ProblyViT.__call__` (nur B) → `RepresenterPredictor.__call__` → `_probabilities` → `represent` → sampler → `LogitsViT.forward` (A: `Logits.forward`) → `ViTForImageClassification`

**Zurück:**
`logit_classifier` → `.numpy()` → `uncertainty_from_probabilities` → `quantify` → `values - normalization_value` → `ExactComputer`

---

## Tests

**[tests/shapiq_games/test_probly_uncertainty.py](tests/shapiq_games/test_probly_uncertainty.py)**

1 Spiel [33](tests/shapiq_games/test_probly_uncertainty.py#L33) ·
2 Variante A [127](tests/shapiq_games/test_probly_uncertainty.py#L127) ·
3 Variante B [264](tests/shapiq_games/test_probly_uncertainty.py#L264) ·
4 A = B [395](tests/shapiq_games/test_probly_uncertainty.py#L395) (`_variant_a` [417](tests/shapiq_games/test_probly_uncertainty.py#L417))
