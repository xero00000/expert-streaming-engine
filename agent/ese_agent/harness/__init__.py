"""Harness² two-level recursive self-improvement engine for ESE Agent.

Implements:
- 8 editable, versioned harness components with deterministic KV-prefix hashing & rollback
- Task-level recursion: Propose (K invariant + K domain) -> Parallel Multi-Slot ESE Probe -> Contrastive Compose
- Harnessing-level recursion: Persistent Experience Reflector & Improvement Harness
"""

from ese_agent.harness.evolve import (
    EditProposal,
    EvolveConfig,
    EvolveOutcome,
    HarnessEvolver,
    ProbeTrace,
)
from ese_agent.harness.reflector import (
    ExperienceReflector,
    ImprovementHarness,
    ImprovementLesson,
)
from ese_agent.harness.surface import (
    HARNESS_COMPONENTS,
    HarnessEdit,
    HarnessSnapshot,
    HarnessSurface,
)

__all__ = [
    "HARNESS_COMPONENTS",
    "EditProposal",
    "EvolveConfig",
    "EvolveOutcome",
    "ExperienceReflector",
    "HarnessEdit",
    "HarnessEvolver",
    "HarnessSnapshot",
    "HarnessSurface",
    "ImprovementHarness",
    "ImprovementLesson",
    "ProbeTrace",
]
