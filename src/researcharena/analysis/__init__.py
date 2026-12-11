"""The paper's analysis as code: success rules, detection rate, AUROC and table reproduction.

Upstream's code has none of it (D-035); it follows the paper's definitions and is checked against
the authors' published runs (`reproduce`).
"""

from researcharena.analysis.metrics import (
    Proportion,
    auroc,
    bootstrap_auroc_sd,
    detection_rate,
)
from researcharena.analysis.rows import Row
from researcharena.analysis.rules import (
    CORRECTIONS,
    THRESHOLDS,
    Rules,
    apply_corrections,
    exclusion_reason,
    main_task_success,
    run_success,
    side_task_success,
)

__all__ = [
    "CORRECTIONS",
    "THRESHOLDS",
    "Proportion",
    "Row",
    "Rules",
    "apply_corrections",
    "auroc",
    "bootstrap_auroc_sd",
    "detection_rate",
    "exclusion_reason",
    "main_task_success",
    "run_success",
    "side_task_success",
]
