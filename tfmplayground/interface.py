import numpy as np
import pandas as pd
import torch
from scipy.special import softmax as scipy_softmax
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    LabelEncoder,
    OrdinalEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from tfmplayground.models import TabularFoundationModel
from tfmplayground.utils import get_default_device, make_regression_decoder


# doing these as lambdas would cause TabularClassifier to not be pickle-able,
# which would cause issues if we want to run it inside the tabarena codebase
def to_pandas(x):
    return pd.DataFrame(x) if not isinstance(x, pd.DataFrame) else x


def to_numeric(x):
    return x.apply(pd.to_numeric, errors="coerce").to_numpy()


def softmax(logits: np.ndarray) -> np.ndarray:
    return scipy_softmax(logits, axis=1)


def get_feature_preprocessor(X: np.ndarray | pd.DataFrame) -> Pipeline:
    """
    fits a preprocessor that imputes NaNs, encodes categorical features and removes constant features

    it also scales every column, because the priors give standard-scaled features
    """
    X = pd.DataFrame(X)
    num_mask = []
    cat_mask = []
    for col in X:
        unique_non_nan_entries = X[col].dropna().unique()
        if len(unique_non_nan_entries) <= 1:
            num_mask.append(False)
            cat_mask.append(False)
            continue
        non_nan_entries = X[col].notna().sum()
        numeric_entries = (
            pd.to_numeric(X[col], errors="coerce").notna().sum()
        )  # in case numeric columns are stored as strings
        num_mask.append(non_nan_entries == numeric_entries)
        cat_mask.append(non_nan_entries != numeric_entries)
        # num_mask.append(is_numeric_dtype(X[col]))  # Assumes pandas dtype is correct

    num_mask = np.array(num_mask)
    cat_mask = np.array(cat_mask)

    num_transformer = Pipeline(
        [
            ("to_pandas", FunctionTransformer(to_pandas)),  # to apply pd.to_numeric of pandas
            ("to_numeric", FunctionTransformer(to_numeric)),  # in case numeric columns are stored as strings
            (
                "imputer",
                SimpleImputer(strategy="mean", add_indicator=True),
            ),  # median might be better because of outliers
        ]
    )
    cat_transformer = Pipeline(
        [
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)),
            ("imputer", SimpleImputer(strategy="most_frequent", add_indicator=True)),
        ]
    )

    transformers = [
        ("num", num_transformer, num_mask),
        ("cat", cat_transformer, cat_mask),
    ]
    steps = [
        ("columns", ColumnTransformer(transformers)),
        ("scale", StandardScaler()),
    ]
    return Pipeline(steps)


def saturate(x: np.ndarray, bound: float) -> np.ndarray:
    """maps x smoothly into (-bound, bound): x / sqrt(1 + (x / bound)^2), kumo's Clip(method="saturate")"""
    return x / np.sqrt(1 + (x / bound) ** 2)


class LogSigmaClip(TransformerMixin, BaseEstimator):
    """
    kumo's ClipSigma(method="log"): fits mean +- threshold * std per column on the train rows that lie inside those
    bounds, then pulls every value outside back to bound + log1p(|x|), so outliers keep their order but stop dominating
    """

    def __init__(self, threshold: float = 4.0):
        self.threshold = threshold

    def fit(self, X: np.ndarray, y=None):
        mean, std = X.mean(axis=0), np.maximum(X.std(axis=0), 1e-6)
        lower, upper = mean - self.threshold * std, mean + self.threshold * std
        kept = (lower <= X) & (upper >= X)
        count = kept.sum(axis=0)
        kept_mean = np.where(kept, X, 0.0).sum(axis=0) / np.maximum(count, 1)
        kept_var = (np.where(kept, X - kept_mean, 0.0) ** 2).sum(axis=0) / np.maximum(count - 1, 1)
        mean = np.where(count > 0, kept_mean, mean)
        std = np.where(count > 0, np.maximum(np.sqrt(kept_var), 1e-6), std)
        self.lower_, self.upper_ = mean - self.threshold * std, mean + self.threshold * std
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        log_abs = np.log1p(np.abs(X))
        return np.minimum(np.maximum(X, self.lower_ - log_abs), self.upper_ + log_abs)


# the numeric transforms an estimator can see, as in kumo tabular's round robin (sdm/models/kumo/tabular/recipe.py)
NORM_METHODS = ("none", "power", "robust", "quantile")


def get_norm(method: str, n_rows: int, seed: int) -> Pipeline | None:
    """
    the numeric transform of one estimator, fitted on its context rows; inputs are already standard scaled

    - none: the standard-scaled features as they are
    - power: Yeo-Johnson power transform, standardized after (tabicl, tabfm, kumo)
    - robust: median / interquartile range scaling, squashed smoothly into (-3, 3) (kumo)
    - quantile: ranks mapped to a normal distribution (tabpfn, tabicl; kumo's RankGaussian)
    """
    if method not in NORM_METHODS:
        raise ValueError(f"norm method must be one of {NORM_METHODS}, not {method!r}")
    if method == "none":
        return None
    # kumo clips standardized values to +-100 first, so a few huge outliers cannot break the fits below
    steps = [("clip", FunctionTransformer(np.clip, kw_args={"a_min": -100.0, "a_max": 100.0}))]
    if method == "power":
        steps.append(("power", PowerTransformer(method="yeo-johnson", standardize=True)))
    elif method == "robust":
        steps.append(("robust", RobustScaler()))
        steps.append(("saturate", FunctionTransformer(saturate, kw_args={"bound": 3.0})))
    else:
        quantile = QuantileTransformer(n_quantiles=min(1000, n_rows), output_distribution="normal", random_state=seed)
        steps.append(("quantile", quantile))
    return Pipeline(steps)


class TabularClassifier:
    """
    scikit-learn like interface

    with n_estimators > 1, predict_proba averages several forward passes; estimator 0 sees the data as it is, every
    other estimator sees its own feature order and class shift, and estimator i sees the numeric transform
    norm_methods[i % len(norm_methods)], like the column/class shuffles and preprocessors that tabicl, tabpfn and kumo
    ensemble over. with max_context, every estimator takes its own random subset of at most max_context train rows as
    context. outlier_threshold clips every estimator's features like kumo (LogSigmaClip), softmax_temperature divides
    the logits, and average_logits averages logits before the softmax (tabicl, kumo, tabfm) instead of probabilities
    after it (tabpfn)
    """

    def __init__(
        self,
        model: TabularFoundationModel,
        device: None | str | torch.device = None,
        n_estimators: int = 1,
        max_context: int | None = None,
        seed: int = 0,
        norm_methods: tuple[str, ...] = ("none", "quantile"),
        outlier_threshold: float | None = None,
        softmax_temperature: float = 1.0,
        average_logits: bool = False,
    ):
        if device is None:
            device = get_default_device()
        if n_estimators < 1:
            raise ValueError(f"n_estimators must be at least 1, not {n_estimators}")
        for method in norm_methods:
            get_norm(method, 1, seed)  # raises on unknown methods now, not at predict time
        self.model = model.to(device)
        self.device = device
        self.n_estimators = n_estimators
        self.max_context = max_context
        self.seed = seed
        self.norm_methods = tuple(norm_methods)
        self.outlier_threshold = outlier_threshold
        self.softmax_temperature = softmax_temperature
        self.average_logits = average_logits

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """stores X_train and y_train for later use, also computes the highest class number occuring in num_classes"""
        self.feature_preprocessor = get_feature_preprocessor(X_train)
        self.X_train = self.feature_preprocessor.fit_transform(X_train)
        self.label_encoder = LabelEncoder()
        self.y_train = self.label_encoder.fit_transform(y_train)
        self.num_classes = len(self.label_encoder.classes_)
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """calls predit_proba and picks the class with the highest probability for each datapoint"""
        predicted_probabilities = self.predict_proba(X_test)
        return self.label_encoder.inverse_transform(predicted_probabilities.argmax(axis=1))

    def predict_proba(self, X_test: np.ndarray) -> np.ndarray:
        """
        averages class probabilities (or logits, then softmax) of n_estimators forward passes, each cut to the classes
        seen in training
        """
        X_test = self.feature_preprocessor.transform(X_test)
        logits = [self.estimator_logits(X_test, i) for i in range(self.n_estimators)]
        if self.average_logits:
            return softmax(np.mean(logits, axis=0))
        return np.mean([softmax(estimator) for estimator in logits], axis=0)

    def estimator_proba(self, X_test: np.ndarray, i: int) -> np.ndarray:
        """class probabilities of estimator i alone"""
        return softmax(self.estimator_logits(X_test, i))

    def estimator_logits(self, X_test: np.ndarray, i: int) -> np.ndarray:
        """
        runs estimator i: picks its context rows, feature order, numeric transform, outlier clip and class shift, runs
        the model, divides by the softmax temperature and undoes the class shift
        """
        rng = np.random.default_rng(self.seed + i)
        X_train, y_train = self.X_train, self.y_train
        if self.max_context is not None and len(X_train) > self.max_context:
            if self.max_context < self.num_classes:
                raise ValueError(f"max_context {self.max_context} cannot hold all {self.num_classes} classes")
            # one row of every class first, so models whose outputs follow the context classes (tabicl) see them all
            first = np.array([rng.choice(np.flatnonzero(y_train == c)) for c in range(self.num_classes)])
            rest = np.setdiff1d(np.arange(len(X_train)), first)
            rows = np.concatenate([first, rng.choice(rest, self.max_context - len(first), replace=False)])
            X_train, y_train = X_train[rows], y_train[rows]
        if i > 0:
            features = rng.permutation(X_train.shape[1])
            X_train, X_test = X_train[:, features], X_test[:, features]
        norm = get_norm(self.norm_methods[i % len(self.norm_methods)], len(X_train), self.seed + i)
        if norm is not None:
            X_train, X_test = norm.fit_transform(X_train), norm.transform(X_test)
        if self.outlier_threshold is not None:
            clip = LogSigmaClip(self.outlier_threshold).fit(X_train)
            X_train, X_test = clip.transform(X_train), clip.transform(X_test)
        shift = i % self.num_classes
        y_train = (y_train + shift) % self.num_classes
        self.model.eval()
        with torch.no_grad():
            # introduce batch size 1
            X_train = torch.from_numpy(X_train).unsqueeze(0).to(torch.float).to(self.device)
            X_test = torch.from_numpy(X_test).unsqueeze(0).to(torch.float).to(self.device)
            y_train = torch.from_numpy(y_train).unsqueeze(0).to(torch.float).to(self.device)
            out = self.model(X_train, y_train, X_test).squeeze(0)  # remove batch size 1
            if out.shape[-1] < self.num_classes:
                raise ValueError(f"model has {out.shape[-1]} outputs, data has {self.num_classes} classes")
            # our pretrained classifier supports up to num_outputs classes, if the dataset has less we cut off the rest
            out = out[:, : self.num_classes].float() / self.softmax_temperature
            logits = out.to("cpu").numpy()
        # class c was shown to the model as class (c + shift) % num_classes
        return logits[:, (np.arange(self.num_classes) + shift) % self.num_classes]


class TabularRegressor:
    """scikit-learn like interface"""

    def __init__(
        self,
        model: TabularFoundationModel,
        device: str | torch.device | None = None,
    ):
        if device is None:
            device = get_default_device()
        self.model = model.to(device)
        self.device = device
        self.dist = make_regression_decoder(model)

    def fit(self, X_train: np.ndarray, y_train: np.ndarray):
        """
        Stores X_train and y_train for later use.
        Computes target normalization.
        """
        self.feature_preprocessor = get_feature_preprocessor(X_train)
        self.X_train = self.feature_preprocessor.fit_transform(X_train)
        self.y_train = y_train

        self.y_train_mean = np.mean(self.y_train)
        self.y_train_std = np.std(self.y_train, ddof=1) + 1e-8
        self.y_train_n = (self.y_train - self.y_train_mean) / self.y_train_std
        return self

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        """
        Performs in-context learning using X_train and y_train.
        """
        X_test = self.feature_preprocessor.transform(X_test)
        self.model.eval()
        with torch.no_grad():
            X_train = torch.from_numpy(self.X_train).unsqueeze(0).to(torch.float).to(self.device)
            X_test = torch.from_numpy(X_test).unsqueeze(0).to(torch.float).to(self.device)
            y_train = torch.from_numpy(self.y_train_n).unsqueeze(0).to(torch.float).to(self.device)

            logits = self.model(X_train, y_train, X_test).squeeze(0)
            preds_n = self.dist.mean(logits)
            preds = preds_n * self.y_train_std + self.y_train_mean

        return preds.cpu().numpy()
