"""The probly uncertainty game, tested with a fake member predictor (no torch, no model)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from shapiq import ExactComputer
from shapiq_games.probly_uncertainty import ProblyUncertaintyGame
from tests.shapiq_games.helpers import is_installed

pytestmark = pytest.mark.skipif(not is_installed("probly"), reason="probly is not installed")

N_PLAYERS = 3
ALL_COALITIONS = np.array(list(itertools.product([False, True], repeat=N_PLAYERS)))


class FakeMemberPredictor:
    """A softmax over fixed logits: every present player adds its own logits to every member."""

    def __init__(self, n_players: int = N_PLAYERS, n_members: int = 2, n_classes: int = 3):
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
        name: ProblyUncertaintyGame(predictor, N_PLAYERS, uncertainty=name, normalize=normalize)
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
    values = game(ALL_COALITIONS)
    assert values.shape == (len(ALL_COALITIONS),)
    assert values[0] == pytest.approx(0.0)  # the first coalition is the empty one


def test_total_is_aleatoric_plus_epistemic_for_every_coalition() -> None:
    games = _games(normalize=False)
    total, aleatoric, epistemic = (games[name](ALL_COALITIONS) for name in games)
    np.testing.assert_allclose(total, aleatoric + epistemic)


def test_shapley_values_are_efficient_and_add_up_like_the_uncertainties() -> None:
    games = _games(normalize=True)
    values = {
        name: ExactComputer(game, N_PLAYERS)(index="SV", order=1) for name, game in games.items()
    }
    grand = games["total"](np.ones((1, N_PLAYERS), dtype=bool))[0]
    players = [(i,) for i in range(N_PLAYERS)]
    phi = {name: np.array([v[p] for p in players]) for name, v in values.items()}
    assert phi["total"].sum() == pytest.approx(grand)  # efficiency
    np.testing.assert_allclose(phi["total"], phi["aleatoric"] + phi["epistemic"])  # linearity


def test_values_do_not_depend_on_dtype_batch_or_order() -> None:
    game = _games(normalize=True)["epistemic"]
    together = game(ALL_COALITIONS)
    one_by_one = np.array([game(row[None])[0] for row in ALL_COALITIONS])
    reversed_order = game(ALL_COALITIONS[::-1])[::-1]
    as_integers = game.value_function(ALL_COALITIONS.astype(int)) - game.empty_value
    np.testing.assert_allclose(together, one_by_one)
    np.testing.assert_allclose(together, reversed_order)
    np.testing.assert_allclose(together, as_integers)


def test_an_unknown_uncertainty_is_rejected() -> None:
    with pytest.raises(ValueError, match="uncertainty must be one of"):
        ProblyUncertaintyGame(FakeMemberPredictor(), N_PLAYERS, uncertainty="variance")  # type: ignore[arg-type]


def test_a_predictor_with_the_wrong_shape_is_rejected() -> None:
    def flat_predictor(coalitions: np.ndarray) -> np.ndarray:
        return np.full((len(coalitions), 3), 1 / 3)

    with pytest.raises(ValueError, match="n_coalitions, n_members, n_classes"):
        ProblyUncertaintyGame(flat_predictor, N_PLAYERS)
