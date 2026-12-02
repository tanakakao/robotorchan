import itertools

import pytest
import torch
from botorch.models.model import Model

from robotorchan.acquisition.temporal_classification import TemporalClassificationInformationGain


class FixedProbabilityModel(Model):
    def __init__(self, probabilities):
        super().__init__()
        self.register_buffer("probabilities", probabilities)
        self.num_classes = probabilities.shape[-1]

    def posterior(self, X, **kwargs):
        raise NotImplementedError

    def sample_class_probabilities(self, X, sample_shape):
        return self.probabilities.reshape(
            len(self.probabilities), *((1,) * (X.ndim - 2)), *self.probabilities.shape[1:]
        ).expand(*sample_shape, *X.shape[:-2], *self.probabilities.shape[1:])


@pytest.mark.parametrize("classes", [2, 3])
@pytest.mark.parametrize("q", [1, 2])
def test_conditional_label_information(classes, q):
    rng = torch.Generator().manual_seed(12)
    probabilities = torch.rand(5, q + 3, classes, generator=rng, dtype=torch.double)
    probabilities = probabilities / probabilities.sum(-1, keepdim=True)
    model = FixedProbabilityModel(probabilities)
    reference = probabilities.new_zeros(2, 2)
    pending = probabilities.new_zeros(1, 2)
    candidates = probabilities.new_zeros(3, q, 2)
    weights = probabilities.new_tensor([0.25, 0.75])
    acquisition = TemporalClassificationInformationGain(
        model, reference, num_samples=5, weights=weights, X_pending=pending
    )
    expected = probabilities.new_zeros(())
    for r in range(2):
        joint = probabilities.new_zeros(classes, classes**q, classes)
        for p, labels, y in itertools.product(
            range(classes), enumerate(itertools.product(range(classes), repeat=q)), range(classes)
        ):
            index, batch = labels
            likelihood = probabilities[:, 0, p] * probabilities[:, q + 1 + r, y]
            for i, label in enumerate(batch):
                likelihood = likelihood * probabilities[:, i + 1, label]
            joint[p, index, y] = likelihood.mean()
        numerator = joint * joint.sum((1, 2), keepdim=True)
        denominator = joint.sum(1, keepdim=True) * joint.sum(2, keepdim=True)
        expected += weights[r] * (joint * (numerator / denominator).log()).sum()
    torch.testing.assert_close(acquisition(candidates), expected.expand(3))
