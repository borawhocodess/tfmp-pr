import numpy as np
import pytest
import torch

from tfmplayground.interface import TabularClassifier


class NearestNeighbor(torch.nn.Module):
    """
    predicts the class of the nearest train row as logits over 10 outputs, so any feature order or quantile transform
    keeps its answer and a wrong class shift changes it
    """

    def forward(self, X_train: torch.Tensor, y_train: torch.Tensor, X_test: torch.Tensor) -> torch.Tensor:
        nearest = torch.cdist(X_test, X_train).argmin(dim=-1)
        labels = torch.gather(y_train, 1, nearest).long()
        return 10.0 * torch.nn.functional.one_hot(labels, 10).float()


class RecordingNearestNeighbor(NearestNeighbor):
    """
    nearest-neighbor model that records the classes of every context it gets
    """

    def __init__(self) -> None:
        super().__init__()
        self.seen = []

    def forward(self, X_train: torch.Tensor, y_train: torch.Tensor, X_test: torch.Tensor) -> torch.Tensor:
        self.seen.append(set(y_train.long().flatten().tolist()))
        return super().forward(X_train, y_train, X_test)


@pytest.mark.parametrize("n_estimators, max_context", [(1, None), (4, None), (4, 60)])
def test_ensemble_keeps_classes(n_estimators, max_context):
    """Every estimator undoes its class shift, so the ensemble of a nearest-neighbor model predicts the true classes."""
    rng = np.random.default_rng(0)
    centers = 10 * rng.normal(size=(3, 5))
    y = rng.integers(0, 3, 120)
    X = centers[y] + rng.normal(size=(120, 5))
    classifier = TabularClassifier(NearestNeighbor(), "cpu", n_estimators=n_estimators, max_context=max_context)
    classifier.fit(X[:100], np.array(["a", "b", "c"])[y[:100]])
    assert (classifier.predict(X[100:]) == np.array(["a", "b", "c"])[y[100:]]).all()
    assert np.allclose(classifier.predict_proba(X[100:]).sum(axis=1), 1)
    X_test = classifier.feature_preprocessor.transform(X[100:])
    for i in range(n_estimators):
        assert (classifier.estimator_proba(X_test, i).argmax(axis=1) == y[100:]).all()


def test_context_subsets_keep_every_class_and_repeat():
    """A small max_context keeps a one-row minority class, and the same seed gives the same probabilities again."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20200, 3))
    y = np.zeros(20200, dtype=int)
    y[0] = 1
    classifier = TabularClassifier(NearestNeighbor(), "cpu", n_estimators=2, max_context=10)
    classifier.fit(X[:20000], y[:20000])
    X_test = classifier.feature_preprocessor.transform(X[20000:])
    classifier.model = RecordingNearestNeighbor()
    classifier.estimator_proba(X_test, 0)
    assert classifier.model.seen == [{0, 1}]
    classifier.max_context = None
    np.testing.assert_array_equal(classifier.predict_proba(X[20000:]), classifier.predict_proba(X[20000:]))


@pytest.mark.parametrize("average_logits", [False, True])
def test_every_norm_method_keeps_classes(average_logits):
    """Each numeric transform, the outlier clip and the temperature keep a nearest-neighbor ensemble's answers."""
    rng = np.random.default_rng(0)
    centers = 10 * rng.normal(size=(3, 5))
    y = rng.integers(0, 3, 120)
    X = centers[y] + rng.normal(size=(120, 5))
    X[0, 0] = 1e6  # one huge outlier, which the clips have to survive
    classifier = TabularClassifier(
        NearestNeighbor(),
        "cpu",
        n_estimators=4,
        norm_methods=("none", "power", "robust", "quantile"),
        outlier_threshold=4.0,
        softmax_temperature=0.9,
        average_logits=average_logits,
    )
    classifier.fit(X[:100], y[:100])
    probabilities = classifier.predict_proba(X[100:])
    assert np.allclose(probabilities.sum(axis=1), 1)
    assert (probabilities.argmax(axis=1) == y[100:]).all()


def test_defaults_average_probabilities_at_temperature_one():
    """The defaults keep the old behaviour: probabilities of the plain softmax, averaged."""
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(60, 4)), rng.integers(0, 2, 60)
    classifier = TabularClassifier(NearestNeighbor(), "cpu", n_estimators=2).fit(X[:50], y[:50])
    X_test = classifier.feature_preprocessor.transform(X[50:])
    expected = np.mean([classifier.estimator_proba(X_test, i) for i in range(2)], axis=0)
    np.testing.assert_allclose(classifier.predict_proba(X[50:]), expected)


def test_log_sigma_clip_matches_kumo():
    """Values inside mean +- 4 std stay, an outlier is pulled back to the bound plus log1p of its size."""
    from tfmplayground.interface import LogSigmaClip

    X = np.concatenate([np.random.default_rng(0).normal(size=(1000, 1)), [[1000.0]]])
    clip = LogSigmaClip(4.0).fit(X)
    out = clip.transform(X)
    np.testing.assert_array_equal(out[:-1], X[:-1])
    assert out[-1, 0] == pytest.approx(clip.upper_[0] + np.log1p(1000.0))
