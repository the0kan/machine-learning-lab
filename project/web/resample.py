"""Generate the windowed sinc coefficients used by scipy.signal.resample_poly."""

import json
from pathlib import Path

from scipy.signal import firwin

filters = {}
for up, down in [(1, 2), (320, 441)]:
    filters[str(up)] = (
        (firwin(20 * down + 1, 1 / down, window=("kaiser", 5.0)) * up)
        .astype("float32")
        .tolist()
    )
Path("project/web/filters.json").write_text(json.dumps(filters))
