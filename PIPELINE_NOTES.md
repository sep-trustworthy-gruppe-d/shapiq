# Pipeline: wo was liegt

![Ablauf](PIPELINE_NOTES.svg)

---

## Wo

**[src/shapiq_games/probly_uncertainty.py](src/shapiq_games/probly_uncertainty.py)**

*Spiel:*
`MemberPredictor` [48](src/shapiq_games/probly_uncertainty.py#L48) ·
`ProblyUncertaintyGame.__init__` [83](src/shapiq_games/probly_uncertainty.py#L83) ·
`value_function` [120](src/shapiq_games/probly_uncertainty.py#L120) ·
`_uncertainty_of` [125](src/shapiq_games/probly_uncertainty.py#L125) ·
`uncertainty_from_probabilities` [141](src/shapiq_games/probly_uncertainty.py#L141) ·
`quantify` [161](src/shapiq_games/probly_uncertainty.py#L161)

*RepresenterPredictor:*
`RepresenterPredictor` [197](src/shapiq_games/probly_uncertainty.py#L197) ·
`__init__` [236](src/shapiq_games/probly_uncertainty.py#L236) ·
Dropout-Check [274](src/shapiq_games/probly_uncertainty.py#L274) ·
`__call__` [283](src/shapiq_games/probly_uncertainty.py#L283) ·
Maske [300](src/shapiq_games/probly_uncertainty.py#L300) ·
`_probabilities` [307](src/shapiq_games/probly_uncertainty.py#L307) ·
`represent` [316](src/shapiq_games/probly_uncertainty.py#L316) ·
`.numpy()` [325](src/shapiq_games/probly_uncertainty.py#L325)

*Dropout-Check und Helfer:*
`_reject_per_input_dropout` [328](src/shapiq_games/probly_uncertainty.py#L328) ·
`vit_for_probly` [365](src/shapiq_games/probly_uncertainty.py#L365) ·
`LogitsViT` [392](src/shapiq_games/probly_uncertainty.py#L392) ·
`forward` [399](src/shapiq_games/probly_uncertainty.py#L399)

**[examples/probly_uncertainty/user_input_cat_example.py](examples/probly_uncertainty/user_input_cat_example.py)**

User-Eingabe (Konstanten) [47](examples/probly_uncertainty/user_input_cat_example.py#L47) ·
`load_cat` [77](examples/probly_uncertainty/user_input_cat_example.py#L77) ·
`build_predictor` [85](examples/probly_uncertainty/user_input_cat_example.py#L85) ·
`vit_for_probly(model)` [94](examples/probly_uncertainty/user_input_cat_example.py#L94) ·
`method.dropout` [96](examples/probly_uncertainty/user_input_cat_example.py#L96) ·
`representer(…)` [97](examples/probly_uncertainty/user_input_cat_example.py#L97) ·
`explain` [105](examples/probly_uncertainty/user_input_cat_example.py#L105) ·
`ExactComputer(…)` [112](examples/probly_uncertainty/user_input_cat_example.py#L112)

**[examples/probly_uncertainty/README.md](examples/probly_uncertainty/README.md)**

Members bauen, von Hand oder mit `vit_for_probly`, Ensemble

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

**Aufbau (der User baut den Representer):**
`build_predictor` → `vit_for_probly` → `method.dropout(…, shared_mask=True)` → `representer(…)` → `token_players` → `RepresenterPredictor.__init__` → `_reject_per_input_dropout`

**Aufbau von Hand** (README, Test `_by_hand`):
`Logits` + Mask-Token → `method.dropout` → `representer(…)` → `token_players` → `RepresenterPredictor.__init__`

**Spiel:**
`explain` → `ProblyUncertaintyGame.__init__` → `MemberPredictor` (= `RepresenterPredictor`)

**Hin:**
`ExactComputer` → `Game.__call__` → `value_function` → `_uncertainty_of` → `RepresenterPredictor.__call__` → `_probabilities` → `represent` → sampler → `LogitsViT.forward` (von Hand: `Logits.forward`) → `ViTForImageClassification`

**Zurück:**
`logit_classifier` → `.numpy()` → `uncertainty_from_probabilities` → `quantify` → `values - normalization_value` → `ExactComputer`

---

## Tests

**[tests/shapiq_games/test_probly_uncertainty.py](tests/shapiq_games/test_probly_uncertainty.py)**

1 Spiel [33](tests/shapiq_games/test_probly_uncertainty.py#L33) ·
2 RepresenterPredictor und Dropout-Check [128](tests/shapiq_games/test_probly_uncertainty.py#L128) ·
3 `vit_for_probly` [340](tests/shapiq_games/test_probly_uncertainty.py#L340) ·
4 von Hand = Helfer [473](tests/shapiq_games/test_probly_uncertainty.py#L473) (`_by_hand` [492](tests/shapiq_games/test_probly_uncertainty.py#L492))
