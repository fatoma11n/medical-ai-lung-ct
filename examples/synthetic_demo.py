from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.preprocessing.normalize_ct import clip_and_normalize
from src.models.simple_cnn import SimpleMedicalCNN
from src.evaluation.metrics import binary_classification_metrics


# Generate synthetic CT-like values.
# No patient or research data are used.
rng = np.random.default_rng(7)

synthetic = rng.normal(
    -500.0,
    350.0,
    size=(8, 128, 128)
).astype(np.float32)

x = clip_and_normalize(synthetic)

tensor = torch.from_numpy(
    x[:, None, :, :]
)

model = SimpleMedicalCNN(
    in_channels=1,
    num_classes=2
)

model.eval()

with torch.no_grad():
    logits = model(tensor)
    probabilities = torch.softmax(
        logits,
        dim=1
    )[:, 1].numpy()

labels = np.array(
    [0, 1, 0, 1, 0, 1, 0, 1]
)

metrics = binary_classification_metrics(
    labels,
    probabilities
)

print("Synthetic demo completed.")
print(metrics)
