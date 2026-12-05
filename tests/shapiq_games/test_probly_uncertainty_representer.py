"""Variant A: the representer predictor, tested with a tiny masked model (no download)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from shapiq import ExactComputer
from shapiq_games.probly_uncertainty import ProblyUncertaintyGame, RepresenterPredictor
from shapiq_games.vision._regions import token_players

torch = pytest.importorskip("torch")
pytest.importorskip("probly")

N_PLAYERS = 4
PATCH_PLAYERS = token_players(4, 2, 2)  # a 4 x 4 patch grid, players are its four quadrants
ALL_COALITIONS = np.array(list(itertools.product([False, True], repeat=N_PLAYERS)))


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


def _predictor(**kwargs) -> RepresenterPredictor:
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


def test_probabilities_have_one_row_per_coalition_member_and_class() -> None:
    probabilities = _predictor()(ALL_COALITIONS)
    assert probabilities.shape == (len(ALL_COALITIONS), 5, 3)
    np.testing.assert_allclose(probabilities.sum(axis=-1), 1.0, rtol=1e-5)


def test_the_patches_of_absent_players_are_hidden() -> None:
    spy = SpyRepresenter()
    predictor = RepresenterPredictor(spy, _inputs(), PATCH_PLAYERS)
    predictor(np.array([[True, False, False, True]]))
    hidden = spy.masks[0][0].numpy().reshape(4, 4)
    expected = np.isin(PATCH_PLAYERS, [1, 2])  # players 1 and 2 are absent
    np.testing.assert_array_equal(hidden, expected)


def test_a_coalition_gets_the_same_members_in_every_call_and_batch() -> None:
    predictor = _predictor(batch_size=5)
    together = predictor(ALL_COALITIONS)
    again = predictor(ALL_COALITIONS)
    one_by_one = np.concatenate([predictor(row[None]) for row in ALL_COALITIONS])
    reversed_order = predictor(ALL_COALITIONS[::-1])[::-1]
    np.testing.assert_allclose(together, again)
    np.testing.assert_allclose(together, one_by_one, rtol=1e-5)
    np.testing.assert_allclose(together, reversed_order, rtol=1e-5)


def test_the_call_does_not_change_the_global_random_state() -> None:
    predictor = _predictor()  # building the model draws its own random weights
    torch.manual_seed(123)
    expected = torch.rand(1)
    torch.manual_seed(123)
    predictor(ALL_COALITIONS[:3])
    assert torch.equal(torch.rand(1), expected)


def test_hiding_patches_changes_the_prediction() -> None:
    probabilities = _predictor()(ALL_COALITIONS[[0, -1]])  # empty and grand coalition
    assert not np.allclose(probabilities[0], probabilities[1])


def test_the_game_with_a_representer_is_efficient_and_additive() -> None:
    predictor = _predictor()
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
def test_invalid_arguments_are_rejected(kwargs: dict, match: str) -> None:
    arguments = {"inputs": _inputs(), "patch_players": PATCH_PLAYERS, **kwargs}
    with pytest.raises(ValueError, match=match):
        RepresenterPredictor(SpyRepresenter(), **arguments)


def test_coalitions_over_the_wrong_number_of_players_are_rejected() -> None:
    with pytest.raises(ValueError, match="4 players"):
        _predictor()(np.ones((1, 3), dtype=bool))
