import json
import platform
from pathlib import Path

import torch

manifest = {
    "seeds": [10, 11, 12],
    "python": platform.python_version(),
    "platform": platform.platform(),
    "threads": torch.get_num_threads(),
    "online": {
        "n": 32,
        "initial_size": 16,
        "batch_size": 4,
        "window_size": 16,
        "num_inducing": 8,
        "epochs": 8,
        "half_life": 0.2,
    },
    "classification": {
        "n": 36,
        "initial_size": 24,
        "horizons": 2,
        "stride": 4,
        "num_samples": 32,
        "fit_steps": 5,
    },
    "adaptation": {"n": 28, "initial_size": 16, "fit_steps": 5, "window_size": 12},
}
Path("temporal-output/manifest.json").write_text(json.dumps(manifest, indent=2))
