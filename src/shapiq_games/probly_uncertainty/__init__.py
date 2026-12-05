"""Games that explain the predictive uncertainty of probly models.

The value of a coalition is an uncertainty measure (total, aleatoric, or epistemic) of a model
with several members, such as a deep ensemble or Monte Carlo dropout, when the members only see
the players in the coalition. The game only needs the members' class probabilities; how they are
produced is up to a :class:`MemberPredictor`, for example a :class:`RepresenterPredictor` around
a probly representer, or a :class:`ProblyViT` that builds one around a vision transformer.
"""

from ._game import MemberPredictor, ProblyUncertaintyGame
from ._probly_vit import ProblyViT
from ._representer import RepresenterPredictor

__all__ = ["MemberPredictor", "ProblyUncertaintyGame", "ProblyViT", "RepresenterPredictor"]
