# Pipeline: wo was liegt

![Ablauf](PIPELINE_NOTES.svg)

---

## Wo

**[src/shapiq_games/probly_uncertainty.py](src/shapiq_games/probly_uncertainty.py)**

*Spiel:*
`MemberPredictor` [50](src/shapiq_games/probly_uncertainty.py#L50) ·
`ProblyUncertaintyGame.__init__` [85](src/shapiq_games/probly_uncertainty.py#L85) ·
`value_function` [122](src/shapiq_games/probly_uncertainty.py#L122) ·
`_uncertainty_of` [127](src/shapiq_games/probly_uncertainty.py#L127) ·
`uncertainty_from_probabilities` [143](src/shapiq_games/probly_uncertainty.py#L143) ·
`quantify` [163](src/shapiq_games/probly_uncertainty.py#L163)

*Variante A:*
`RepresenterPredictor` [199](src/shapiq_games/probly_uncertainty.py#L199) ·
`__init__` [228](src/shapiq_games/probly_uncertainty.py#L228) ·
`__call__` [273](src/shapiq_games/probly_uncertainty.py#L273) ·
Maske [290](src/shapiq_games/probly_uncertainty.py#L290) ·
`_probabilities` [297](src/shapiq_games/probly_uncertainty.py#L297) ·
`represent` [306](src/shapiq_games/probly_uncertainty.py#L306) ·
`.numpy()` [315](src/shapiq_games/probly_uncertainty.py#L315)

*Variante B:*
`ProblyViT.__init__` [346](src/shapiq_games/probly_uncertainty.py#L346) ·
`representer(…)` [385](src/shapiq_games/probly_uncertainty.py#L385) ·
`from_pretrained` [396](src/shapiq_games/probly_uncertainty.py#L396) ·
`__call__` [445](src/shapiq_games/probly_uncertainty.py#L445) ·
`_mc_dropout_copy` [458](src/shapiq_games/probly_uncertainty.py#L458) ·
`LogitsViT` [465](src/shapiq_games/probly_uncertainty.py#L465) ·
`forward` [472](src/shapiq_games/probly_uncertainty.py#L472)

**[examples/probly_uncertainty/explain_cat.py](examples/probly_uncertainty/explain_cat.py)**

`load_cat` [51](examples/probly_uncertainty/explain_cat.py#L51) ·
`build_variant_b` [59](examples/probly_uncertainty/explain_cat.py#L59) ·
`explain` [67](examples/probly_uncertainty/explain_cat.py#L67) ·
`ExactComputer(…)` [74](examples/probly_uncertainty/explain_cat.py#L74)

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
2 Variante A [128](tests/shapiq_games/test_probly_uncertainty.py#L128) ·
3 Variante B [266](tests/shapiq_games/test_probly_uncertainty.py#L266) ·
4 A = B [398](tests/shapiq_games/test_probly_uncertainty.py#L398) (`_variant_a` [421](tests/shapiq_games/test_probly_uncertainty.py#L421))
