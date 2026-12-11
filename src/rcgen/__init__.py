"""
RC-Gen module initialization.
"""
from .base import StreamItem, BaseConcept, BaseScheduler, BaseTransition
from .concepts import HyperplaneConcept, RiverConceptAdapter, GaussianMixtureConcept
from .schedulers import PeriodicScheduler, SemiPeriodicScheduler, ShuffledRoundScheduler, MarkovScheduler
from .transitions import AbruptTransition, GradualSigmoidTransition
from .generator import RCGenStream
from .benchmarks import (
    make_hyperplane_stream,
    make_stagger_stream,
    make_sea_stream,
    make_agrawal_stream,
)

__all__ = [
    "StreamItem",
    "BaseConcept",
    "BaseScheduler",
    "BaseTransition",
    "HyperplaneConcept",
    "RiverConceptAdapter",
    "GaussianMixtureConcept",
    "PeriodicScheduler",
    "SemiPeriodicScheduler",
    "ShuffledRoundScheduler",
    "MarkovScheduler",
    "AbruptTransition",
    "GradualSigmoidTransition",
    "RCGenStream",
    "make_hyperplane_stream",
    "make_stagger_stream",
    "make_sea_stream",
    "make_agrawal_stream",
]
