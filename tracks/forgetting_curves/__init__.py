"""Track 2: which forgetting-curve family predicts held-out recall best."""

from .models import (
    ExponentialCurve,
    LeitnerCurve,
    MODEL_FAMILIES,
    POOLING_REGIMES,
    PowerLawCurve,
    TwoComponentCurve,
    build,
    excluded_counts,
    history_features,
    retention_rows,
)
from .challenge import (
    correlation_decomposition,
    run as run_challenge,
    within_card_shape,
)
from .compare import (
    compare,
    decomposition,
    interval_breakdown,
    observed_interval_shape,
    shape_verdict,
    summarise,
)

__all__ = [
    "ExponentialCurve", "PowerLawCurve", "TwoComponentCurve", "LeitnerCurve",
    "MODEL_FAMILIES", "POOLING_REGIMES", "build", "history_features", "retention_rows", "excluded_counts",
    "compare", "summarise", "decomposition", "interval_breakdown",
    "observed_interval_shape", "shape_verdict",
    "run_challenge", "within_card_shape", "correlation_decomposition",
]
