"""
Standard benchmark suite configurations using RC-Gen.
Provides plug-and-play stream builders for:
- HyperplaneRecurrent (with controllable similarity)
- STAGGER-Recurrent
- SEA-Recurrent
- Agrawal-Recurrent
"""
from typing import Optional, List
import numpy as np
from river.datasets import synth as river_synth
from .generator import RCGenStream
from .concepts import HyperplaneConcept, RiverConceptAdapter
from .schedulers import ShuffledRoundScheduler, PeriodicScheduler, BaseScheduler
from .transitions import AbruptTransition, GradualSigmoidTransition, BaseTransition


def make_hyperplane_stream(
    angles_deg: List[float] = [0.0, 45.0, 90.0, 135.0],
    dim: int = 2,
    segment_length: int = 2000,
    repetitions: int = 3,
    transition: Optional[BaseTransition] = None,
    scheduler: Optional[BaseScheduler] = None,
    feature_noise_std: float = 0.0,
    label_noise: float = 0.0,
    seed: int = 42
) -> RCGenStream:
    """
    Creates a rotating hyperplane recurrent stream with mathematically exact concept similarity.
    Concepts are spaced by the specified angles.
    """
    concepts = []
    for cid, deg in enumerate(angles_deg):
        rad = np.radians(deg)
        if dim == 2:
            concept = HyperplaneConcept.from_angle_2d(cid, rad, bias=0.5, name=f"HP_{deg:.0f}deg")
        else:
            # Multi-dimensional extension
            weights = np.zeros(dim)
            weights[0] = np.cos(rad)
            weights[1] = np.sin(rad)
            concept = HyperplaneConcept(cid, weights, bias=0.5, name=f"HP_{deg:.0f}deg")
        concepts.append(concept)

    sched = scheduler or ShuffledRoundScheduler(segment_length=segment_length, repetitions=repetitions)
    trans = transition or AbruptTransition()

    return RCGenStream(
        concepts=concepts,
        scheduler=sched,
        transition=trans,
        feature_noise_std=feature_noise_std,
        label_noise=label_noise,
        seed=seed
    )


def make_stagger_stream(
    segment_length: int = 2000,
    repetitions: int = 3,
    transition: Optional[BaseTransition] = None,
    scheduler: Optional[BaseScheduler] = None,
    seed: int = 42
) -> RCGenStream:
    """
    Creates STAGGER recurrent stream: 3 concepts, simple boolean rules.
    """
    concepts = [
        RiverConceptAdapter(
            concept_id=0,
            generator_factory=lambda s: river_synth.STAGGER(classification_function=0, seed=s),
            name="STAGGER_C0",
            seed=seed
        ),
        RiverConceptAdapter(
            concept_id=1,
            generator_factory=lambda s: river_synth.STAGGER(classification_function=1, seed=s + 1),
            name="STAGGER_C1",
            seed=seed + 1
        ),
        RiverConceptAdapter(
            concept_id=2,
            generator_factory=lambda s: river_synth.STAGGER(classification_function=2, seed=s + 2),
            name="STAGGER_C2",
            seed=seed + 2
        ),
    ]
    sched = scheduler or ShuffledRoundScheduler(segment_length=segment_length, repetitions=repetitions)
    trans = transition or AbruptTransition()
    return RCGenStream(concepts=concepts, scheduler=sched, transition=trans, seed=seed)


def make_sea_stream(
    segment_length: int = 2000,
    repetitions: int = 3,
    transition: Optional[BaseTransition] = None,
    scheduler: Optional[BaseScheduler] = None,
    seed: int = 42
) -> RCGenStream:
    """
    Creates SEA recurrent stream: 4 concepts, threshold drift on f0 + f1.
    """
    concepts = [
        RiverConceptAdapter(
            concept_id=c,
            generator_factory=lambda s, c=c: river_synth.SEA(variant=c, seed=s),
            name=f"SEA_V{c}",
            seed=seed + c
        )
        for c in range(4)
    ]
    sched = scheduler or ShuffledRoundScheduler(segment_length=segment_length, repetitions=repetitions)
    trans = transition or AbruptTransition()
    return RCGenStream(concepts=concepts, scheduler=sched, transition=trans, seed=seed)


def make_agrawal_stream(
    segment_length: int = 2000,
    repetitions: int = 3,
    transition: Optional[BaseTransition] = None,
    scheduler: Optional[BaseScheduler] = None,
    seed: int = 42
) -> RCGenStream:
    """
    Creates Agrawal recurrent stream: 4 concepts (0, 2, 4, 6), Loan classification rules.
    """
    funcs = [0, 2, 4, 6]
    concepts = [
        RiverConceptAdapter(
            concept_id=i,
            generator_factory=lambda s, f=f: river_synth.Agrawal(classification_function=f, seed=s),
            name=f"Agrawal_F{f}",
            seed=seed + i
        )
        for i, f in enumerate(funcs)
    ]
    sched = scheduler or ShuffledRoundScheduler(segment_length=segment_length, repetitions=repetitions)
    trans = transition or AbruptTransition()
    return RCGenStream(concepts=concepts, scheduler=sched, transition=trans, seed=seed)
