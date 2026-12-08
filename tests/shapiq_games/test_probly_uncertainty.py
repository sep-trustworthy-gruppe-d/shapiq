"""Tests of the probly uncertainty games, in the order of the pipeline.

1. The game, tested with a fake member predictor (no torch, no model).
2. Variant A: the representer predictor, tested with a tiny masked model (no download).
3. Variant B: the vision transformer predictor, tested with a tiny random ViT (no download).
4. Variants A and B give the same game when they are set up with the same model and settings.
"""

from __future__ import annotations

import itertools
import os

import numpy as np
import pytest

from shapiq import ExactComputer
from shapiq_games.probly_uncertainty import (
    ProblyUncertaintyGame,
    ProblyViT,
    RepresenterPredictor,
)
from shapiq_games.vision._regions import token_players

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
pytest.importorskip("probly")

N_PLAYERS = 4
ALL_COALITIONS = np.array(list(itertools.product([False, True], repeat=N_PLAYERS)))


# --- 1. The game, tested with a fake member predictor (no torch, no model) ----------------------
# Diagram (PIPELINE_NOTES.svg): box "ProblyUncertaintyGame" alone; a fake replaces everything below.

N_FAKE_PLAYERS = 3
FAKE_COALITIONS = np.array(list(itertools.product([False, True], repeat=N_FAKE_PLAYERS)))


class FakeMemberPredictor:
    """A softmax over fixed logits: every present player adds its own logits to every member."""

    def __init__(self, n_players: int = N_FAKE_PLAYERS, n_members: int = 2, n_classes: int = 3):
        rng = np.random.default_rng(0)
        self.base = rng.normal(size=(n_members, n_classes))
        self.weights = rng.normal(size=(n_players, n_members, n_classes))

    def __call__(self, coalitions: np.ndarray) -> np.ndarray:
        present = np.asarray(coalitions, dtype=float)
        logits = self.base[None] + np.einsum("cp,pmk->cmk", present, self.weights)
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)


def _games(*, normalize: bool) -> dict[str, ProblyUncertaintyGame]:
    predictor = FakeMemberPredictor()
    return {
        name: ProblyUncertaintyGame(
            predictor, N_FAKE_PLAYERS, uncertainty=name, normalize=normalize
        )
        for name in ("total", "aleatoric", "epistemic")
    }


def test_matches_the_hand_computed_example() -> None:
    """Three members from the learning path: TU 0.802, AU 0.780, EU 0.022 nats."""
    probabilities = np.array([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.8, 0.1, 0.1]])

    def predictor(coalitions: np.ndarray) -> np.ndarray:
        return np.broadcast_to(probabilities, (len(coalitions), 3, 3))

    expected = {"total": 0.802, "aleatoric": 0.780, "epistemic": 0.022}
    for name, value in expected.items():
        game = ProblyUncertaintyGame(predictor, 2, uncertainty=name, normalize=False)
        assert game(np.array([[True, True]]))[0] == pytest.approx(value, abs=1e-3)


def test_one_value_per_coalition_and_zero_for_the_empty_one() -> None:
    game = _games(normalize=True)["total"]
    values = game(FAKE_COALITIONS)
    assert values.shape == (len(FAKE_COALITIONS),)
    assert values[0] == pytest.approx(0.0)  # the first coalition is the empty one


def test_total_is_aleatoric_plus_epistemic_for_every_coalition() -> None:
    games = _games(normalize=False)
    total, aleatoric, epistemic = (games[name](FAKE_COALITIONS) for name in games)
    np.testing.assert_allclose(total, aleatoric + epistemic)


def test_shapley_values_are_efficient_and_add_up_like_the_uncertainties() -> None:
    games = _games(normalize=True)
    values = {
        name: ExactComputer(game, N_FAKE_PLAYERS)(index="SV", order=1)
        for name, game in games.items()
    }
    grand = games["total"](np.ones((1, N_FAKE_PLAYERS), dtype=bool))[0]
    players = [(i,) for i in range(N_FAKE_PLAYERS)]
    phi = {name: np.array([v[p] for p in players]) for name, v in values.items()}
    assert phi["total"].sum() == pytest.approx(grand)  # efficiency
    np.testing.assert_allclose(phi["total"], phi["aleatoric"] + phi["epistemic"])  # linearity


def test_values_do_not_depend_on_dtype_batch_or_order() -> None:
    game = _games(normalize=True)["epistemic"]
    together = game(FAKE_COALITIONS)
    one_by_one = np.array([game(row[None])[0] for row in FAKE_COALITIONS])
    reversed_order = game(FAKE_COALITIONS[::-1])[::-1]
    as_integers = game.value_function(FAKE_COALITIONS.astype(int)) - game.empty_value
    np.testing.assert_allclose(together, one_by_one)
    np.testing.assert_allclose(together, reversed_order)
    np.testing.assert_allclose(together, as_integers)


def test_an_unknown_uncertainty_is_rejected() -> None:
    with pytest.raises(ValueError, match="uncertainty must be one of"):
        ProblyUncertaintyGame(FakeMemberPredictor(), N_FAKE_PLAYERS, uncertainty="variance")  # type: ignore[arg-type]


def test_a_predictor_with_the_wrong_shape_is_rejected() -> None:
    def flat_predictor(coalitions: np.ndarray) -> np.ndarray:
        return np.full((len(coalitions), 3), 1 / 3)

    with pytest.raises(ValueError, match="n_coalitions, n_members, n_classes"):
        ProblyUncertaintyGame(flat_predictor, N_FAKE_PLAYERS)


# --- 2. Variant A: the representer predictor, tested with a tiny masked model (no download) -----
# Diagram: box "RepresenterPredictor" with a real probly representer, on a tiny model.

PATCH_PLAYERS = token_players(4, 2, 2)  # a 4 x 4 patch grid, players are its four quadrants


class TinyMaskedClassifier(torch.nn.Module):
    """Embeds 16 patches, replaces hidden ones by a mask token, and classifies their mean."""

    def __init__(self, n_patches: int = 16, dim: int = 8, n_classes: int = 3):
        super().__init__()
        generator = torch.Generator().manual_seed(0)
        self.embed = torch.nn.Linear(dim, dim)
        self.head = torch.nn.Linear(dim, n_classes)
        self.mask_token = torch.nn.Parameter(torch.zeros(dim))
        for parameter in self.parameters():
            torch.nn.init.normal_(parameter, generator=generator)
        self.n_patches = n_patches

    def forward(self, patches, bool_masked_pos=None):
        tokens = self.embed(patches)
        if bool_masked_pos is not None:
            tokens = torch.where(bool_masked_pos[..., None], self.mask_token, tokens)
        return self.head(tokens.mean(dim=1))


def _dropout_representer(num_samples: int = 5):
    from probly import method
    from probly.representer import representer

    model = TinyMaskedClassifier().eval()
    predictor = method.dropout(model, p=0.3, predictor_type="logit_classifier", shared_mask=True)
    return representer(predictor, num_samples=num_samples)


def _inputs():
    return torch.randn(1, 16, 8, generator=torch.Generator().manual_seed(1))


def _representer_predictor(**kwargs) -> RepresenterPredictor:
    return RepresenterPredictor(_dropout_representer(), _inputs(), PATCH_PLAYERS, **kwargs)


class SpyRepresenter:
    """Records the masks it receives and returns uniform probabilities for two members."""

    def __init__(self):
        self.masks = []

    def represent(self, inputs, bool_masked_pos):
        self.masks.append(bool_masked_pos.clone())
        probabilities = torch.full((len(inputs), 2, 3), 1 / 3)
        sample = type("Sample", (), {})()
        sample.tensor = type("Distributions", (), {"probabilities": probabilities})()
        return sample


def test_representer_probabilities_have_one_row_per_coalition_member_and_class() -> None:
    probabilities = _representer_predictor()(ALL_COALITIONS)
    assert probabilities.shape == (len(ALL_COALITIONS), 5, 3)
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0, rtol=1e-5)


def test_representer_hides_the_patches_of_absent_players() -> None:
    spy = SpyRepresenter()
    predictor = RepresenterPredictor(spy, _inputs(), PATCH_PLAYERS)
    predictor(np.array([[True, False, False, True]]))
    hidden = spy.masks[0][0].numpy().reshape(4, 4)
    expected = np.isin(PATCH_PLAYERS, [1, 2])  # players 1 and 2 are absent
    np.testing.assert_array_equal(hidden, expected)


def test_representer_gives_a_coalition_the_same_members_in_every_call_and_batch() -> None:
    predictor = _representer_predictor(batch_size=5)
    together = predictor(ALL_COALITIONS)
    again = predictor(ALL_COALITIONS)
    one_by_one = np.concatenate([predictor(row[None]) for row in ALL_COALITIONS])
    reversed_order = predictor(ALL_COALITIONS[::-1])[::-1]
    np.testing.assert_allclose(together, again)
    np.testing.assert_allclose(together, one_by_one, rtol=1e-5)
    np.testing.assert_allclose(together, reversed_order, rtol=1e-5)


def test_representer_call_does_not_change_the_global_random_state() -> None:
    predictor = _representer_predictor()  # building the model draws its own random weights
    torch.manual_seed(123)
    expected = torch.rand(1)
    torch.manual_seed(123)
    predictor(ALL_COALITIONS[:3])
    assert torch.equal(torch.rand(1), expected)


def test_representer_hiding_patches_changes_the_prediction() -> None:
    probabilities = _representer_predictor()(ALL_COALITIONS[[0, -1]])  # empty and grand coalition
    assert not np.allclose(probabilities[0], probabilities[1])


def test_the_game_with_a_representer_is_efficient_and_additive() -> None:
    predictor = _representer_predictor()
    phi = {}
    for name in ("total", "aleatoric", "epistemic"):
        game = ProblyUncertaintyGame(predictor, N_PLAYERS, uncertainty=name)
        values = ExactComputer(game, N_PLAYERS)(index="SV", order=1)
        phi[name] = np.array([values[(i,)] for i in range(N_PLAYERS)])
        grand = game(np.ones((1, N_PLAYERS), dtype=bool))[0]
        assert phi[name].sum() == pytest.approx(grand, abs=1e-6)
    np.testing.assert_allclose(phi["total"], phi["aleatoric"] + phi["epistemic"], atol=1e-6)


def test_a_representer_without_distributions_is_rejected() -> None:
    from probly import method
    from probly.representer import representer

    raw = representer(method.dropout(TinyMaskedClassifier().eval(), p=0.3), num_samples=2)
    predictor = RepresenterPredictor(raw, _inputs(), PATCH_PLAYERS)
    with pytest.raises(TypeError, match="predictor_type"):
        predictor(ALL_COALITIONS[:1])


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"inputs": torch.zeros(2, 16, 8)}, "batch of one"),
        ({"patch_players": np.array([-1, 0])}, "numbered from zero"),
        ({"batch_size": 0}, "at least one"),
    ],
)
def test_representer_invalid_arguments_are_rejected(kwargs: dict, match: str) -> None:
    arguments = {"inputs": _inputs(), "patch_players": PATCH_PLAYERS, **kwargs}
    with pytest.raises(ValueError, match=match):
        RepresenterPredictor(SpyRepresenter(), **arguments)


def test_representer_rejects_coalitions_over_the_wrong_number_of_players() -> None:
    with pytest.raises(ValueError, match="4 players"):
        _representer_predictor()(np.ones((1, 3), dtype=bool))


# --- 3. Variant B: the vision transformer predictor, tested with a tiny random ViT --------------
# Diagram: the housing "ProblyViT (Gehäuse B)" with all three boxes inside, on a tiny ViT.


def _tiny_vit(**config):
    """A ViT on 32 x 32 images with 8 x 8 patches, i.e. a 4 x 4 patch grid, and 5 classes."""
    torch.manual_seed(0)
    settings = {
        "image_size": 32,
        "patch_size": 8,
        "hidden_size": 16,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "intermediate_size": 32,
        "num_labels": 5,
        **config,
    }
    return transformers.ViTForImageClassification(transformers.ViTConfig(**settings)).eval()


def _pixel_values():
    return torch.randn(1, 3, 32, 32, generator=torch.Generator().manual_seed(1))


def _vit_predictor(model=None, **kwargs) -> ProblyViT:
    arguments = {"grid": 2, "p": 0.3, "num_samples": 5, **kwargs}
    return ProblyViT(model or _tiny_vit(), _pixel_values(), **arguments)


def test_vit_probabilities_have_one_row_per_coalition_member_and_class() -> None:
    probabilities = _vit_predictor()(ALL_COALITIONS)
    assert probabilities.shape == (len(ALL_COALITIONS), 5, 5)
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0, rtol=1e-5)


def test_vit_the_given_model_stays_unchanged() -> None:
    model = _tiny_vit()
    before = {name: value.clone() for name, value in model.state_dict().items()}
    _vit_predictor(model)(ALL_COALITIONS[:2])
    assert model.vit.embeddings.mask_token is None
    assert not model.training
    assert len(list(model.modules())) == len(list(_tiny_vit().modules()))  # no dropout added
    after = model.state_dict()
    assert before.keys() == after.keys()
    assert all(torch.equal(before[name], after[name]) for name in before)


@pytest.mark.parametrize("dropout", [0.0, 0.5])
def test_vit_gives_a_coalition_the_same_members_in_every_call_and_batch(dropout: float) -> None:
    model = _tiny_vit(hidden_dropout_prob=dropout)  # the model's own dropout must not matter
    predictor = _vit_predictor(model, batch_size=5)
    together = predictor(ALL_COALITIONS)
    again = predictor(ALL_COALITIONS)
    one_by_one = np.concatenate([predictor(row[None]) for row in ALL_COALITIONS])
    reversed_order = predictor(ALL_COALITIONS[::-1])[::-1]
    np.testing.assert_allclose(together, again)
    np.testing.assert_allclose(together, one_by_one, rtol=1e-5)
    np.testing.assert_allclose(together, reversed_order, rtol=1e-5)


def test_vit_the_members_differ_and_hiding_patches_changes_the_prediction() -> None:
    probabilities = _vit_predictor()(ALL_COALITIONS[[0, -1]])  # empty and grand coalition
    assert not np.allclose(probabilities[1, 0], probabilities[1, 1])
    assert not np.allclose(probabilities[0], probabilities[1])


def test_vit_call_does_not_change_the_global_random_state() -> None:
    predictor = _vit_predictor()  # building the model draws its own random weights
    torch.manual_seed(123)
    expected = torch.rand(1)
    torch.manual_seed(123)
    predictor(ALL_COALITIONS[:3])
    assert torch.equal(torch.rand(1), expected)


@pytest.mark.parametrize(
    ("grid", "expected"),
    [
        (1, np.zeros((4, 4), dtype=int)),
        (2, np.array([[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 3, 3], [2, 2, 3, 3]])),
        (3, np.array([[0, 0, 1, 2], [0, 0, 1, 2], [3, 3, 4, 5], [6, 6, 7, 8]])),
        (4, np.arange(16).reshape(4, 4)),
    ],
)
def test_vit_the_players_are_a_grid_over_the_patches(grid: int, expected: np.ndarray) -> None:
    predictor = _vit_predictor(grid=grid)
    assert predictor.n_players == grid * grid
    np.testing.assert_array_equal(predictor.patch_players, expected)


def test_vit_the_categories_come_from_the_model_config() -> None:
    assert _vit_predictor().categories == [f"LABEL_{i}" for i in range(5)]


def test_the_game_with_the_vit_is_efficient_and_additive() -> None:
    predictor = _vit_predictor()
    phi = {}
    for name in ("total", "aleatoric", "epistemic"):
        game = ProblyUncertaintyGame(predictor, N_PLAYERS, uncertainty=name)
        values = ExactComputer(game, N_PLAYERS)(index="SV", order=1)
        phi[name] = np.array([values[(i,)] for i in range(N_PLAYERS)])
        grand = game(np.ones((1, N_PLAYERS), dtype=bool))[0]
        assert phi[name].sum() == pytest.approx(grand, abs=1e-6)
    np.testing.assert_allclose(phi["total"], phi["aleatoric"] + phi["epistemic"], atol=1e-6)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"grid": 0}, "between 1 and 4"),
        ({"grid": 5}, "between 1 and 4"),
        ({"num_samples": 0}, "at least one"),
    ],
)
def test_vit_invalid_arguments_are_rejected(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        _vit_predictor(**kwargs)


@pytest.mark.skipif(
    os.environ.get("SHAPIQ_RUN_HEAVY_TESTS") != "1",
    reason="set SHAPIQ_RUN_HEAVY_TESTS=1 to run tests that download models and data",
)
def test_the_pretrained_vit_has_a_12_by_12_patch_grid() -> None:
    image = np.random.default_rng(0).integers(0, 256, size=(100, 120, 3), dtype=np.uint8)
    predictor = ProblyViT.from_pretrained(image, grid=2, p=0.1, num_samples=2)
    assert predictor.patch_players.shape == (12, 12)
    assert len(predictor.categories) == 1000
    probabilities = predictor(np.array([[True, False, False, True]]))
    assert probabilities.shape == (1, 2, 1000)


# --- 4. Variants A and B give the same game ------------------------------------------------------
# Diagram: the three boxes built by hand (variant A) against the housing (variant B).
#
# Variant A is built here by hand, as its docstring describes: wrap the Hugging Face model such that
# it returns logits, give it a mask token, insert probly's dropout, and build a representer. The
# test does not reuse any of variant B's code for this, so it checks that B wires the model, the
# mask, the players, and the seed the same way.

GRID = 2
SETTINGS = {"p": 0.3, "num_samples": 5, "seed": 7, "batch_size": 4}


class Logits(torch.nn.Module):
    """Return the logits of a Hugging Face vision transformer as a tensor."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, pixel_values, bool_masked_pos=None):
        return self.model(pixel_values=pixel_values, bool_masked_pos=bool_masked_pos).logits


def _variant_a(seed: int = SETTINGS["seed"]) -> RepresenterPredictor:
    from probly import method
    from probly.representer import representer

    model = _tiny_vit()
    model.vit.embeddings.mask_token = torch.nn.Parameter(torch.zeros(1, 1, 16))
    predictor = method.dropout(
        Logits(model), p=SETTINGS["p"], predictor_type="logit_classifier", shared_mask=True
    )
    members = representer(predictor, num_samples=SETTINGS["num_samples"])
    return RepresenterPredictor(
        members,
        _pixel_values(),
        token_players(4, GRID, GRID),
        seed=seed,
        batch_size=SETTINGS["batch_size"],
    )


def _variant_b() -> ProblyViT:
    return ProblyViT(_tiny_vit(), _pixel_values(), grid=GRID, **SETTINGS)


def test_both_variants_give_the_same_members() -> None:
    np.testing.assert_array_equal(_variant_a()(ALL_COALITIONS), _variant_b()(ALL_COALITIONS))


@pytest.mark.parametrize("uncertainty", ["total", "aleatoric", "epistemic"])
def test_both_variants_give_the_same_game(uncertainty: str) -> None:
    game_a = ProblyUncertaintyGame(_variant_a(), N_PLAYERS, uncertainty=uncertainty)
    game_b = ProblyUncertaintyGame(_variant_b(), N_PLAYERS, uncertainty=uncertainty)
    assert game_a.empty_value == game_b.empty_value
    np.testing.assert_array_equal(game_a(ALL_COALITIONS), game_b(ALL_COALITIONS))


def test_another_seed_gives_other_members() -> None:
    """Guards the tests above: the members depend on the seed, so equality is not trivial."""
    assert not np.allclose(_variant_a(seed=8)(ALL_COALITIONS), _variant_b()(ALL_COALITIONS))
