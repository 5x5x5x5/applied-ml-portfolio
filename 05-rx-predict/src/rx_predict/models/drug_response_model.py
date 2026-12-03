"""Optimized ML model for sub-100ms drug response prediction.

Uses scikit-learn with careful optimization:
- Pre-allocated arrays to avoid GC pressure
- Model warm-up on startup
- Feature hashing for constant-time feature encoding
- Confidence intervals via calibrated predictions
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import numpy.typing as npt
import structlog
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from sklearn.frozen import FrozenEstimator
except ImportError:  # pragma: no cover
    FrozenEstimator = None  # type: ignore[assignment]

from rx_predict.models.feature_processor import FeatureProcessor

logger = structlog.get_logger(__name__)


@dataclass(frozen=True)
class PredictionResult:
    """Single prediction result with confidence."""

    response_probability: float
    confidence_lower: float
    confidence_upper: float
    predicted_class: str
    risk_level: str
    inference_time_ms: float
    model_version: str
    feature_importance: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchPredictionResult:
    """Batch prediction results."""

    predictions: list[PredictionResult]
    total_inference_time_ms: float
    avg_inference_time_ms: float
    model_version: str


# Response class labels
RESPONSE_CLASSES = ["poor_response", "partial_response", "good_response", "excellent_response"]

RISK_THRESHOLDS = {
    "high": 0.3,
    "moderate": 0.5,
    "low": 0.7,
}


def _classify_risk(good_response_prob: float) -> str:
    """Classify risk level based on probability of good/excellent response."""
    if good_response_prob < RISK_THRESHOLDS["high"]:
        return "high_risk"
    elif good_response_prob < RISK_THRESHOLDS["moderate"]:
        return "moderate_risk"
    elif good_response_prob < RISK_THRESHOLDS["low"]:
        return "low_risk"
    return "minimal_risk"


def _wilson_ci(p: float, n_effective: int = 100, z: float = 1.96) -> tuple[float, float]:
    """Compute a consistent 95% Wilson score interval for a predicted probability."""
    denominator = 1.0 + z**2 / n_effective
    center = (p + z**2 / (2.0 * n_effective)) / denominator
    spread = z * np.sqrt((p * (1.0 - p) + z**2 / (4.0 * n_effective)) / n_effective) / denominator
    return max(0.0, float(center - spread)), min(1.0, float(center + spread))


def generate_pharmacogenomic_cohort(
    n_samples: int = 2000,
    random_state: int = 42,
) -> tuple[list[dict[str, Any]], npt.NDArray[np.int64]]:
    """Generate a CPIC/PharmGKB-aligned synthetic pharmacogenomics cohort.

    Models real gene-drug response mechanisms:
    - CYP2D6 poor metabolizers (*3/*4/*5) have poor opioid prodrug activation (codeine/tramadol)
    - CYP2C19 poor metabolizers (*2/*3) have reduced antiplatelet (clopidogrel) efficacy
    - SLCO1B1 *5/*15 impairs hepatic statin uptake (myopathy / poor tolerance)
    - VKORC1 -1639G>A_AA + CYP2C9 *2/*3 cause extreme anticoagulant sensitivity
    - Hepatic/renal impairment, polypharmacy, and advanced age attenuate response
    """
    rng = np.random.default_rng(random_state)
    phenotypes = ["poor", "intermediate", "normal", "rapid", "ultrarapid"]
    pheno_probs = [0.12, 0.22, 0.48, 0.12, 0.06]
    drug_classes = [
        "ssri",
        "statin",
        "anticoagulant",
        "antiplatelet",
        "opioid",
        "ppi",
        "beta_blocker",
        "ace_inhibitor",
    ]

    records: list[dict[str, Any]] = []
    labels = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        pheno = str(rng.choice(phenotypes, p=pheno_probs))
        drug_cls = str(rng.choice(drug_classes))
        age = int(np.clip(rng.normal(52, 17), 18, 92))
        weight = float(np.clip(rng.normal(76, 16), 42, 145))
        height = float(np.clip(rng.normal(170, 10), 145, 200))
        bmi = round(weight / ((height / 100.0) ** 2), 1)

        # Sample alleles consistent with metabolizer phenotype
        if pheno == "poor":
            cyp2d6 = [str(rng.choice(["*4", "*5", "*3"]))]
            cyp2c19 = [str(rng.choice(["*2", "*3"]))]
        elif pheno == "intermediate":
            cyp2d6 = ["*1", str(rng.choice(["*4", "*10", "*41"]))]
            cyp2c19 = ["*1", "*2"]
        elif pheno == "ultrarapid":
            cyp2d6 = ["*1", "*2"]
            cyp2c19 = ["*17"]
        else:
            cyp2d6 = ["*1", "*2"]
            cyp2c19 = ["*1"]

        slco1b1 = [str(rng.choice(["*1A", "*5", "*15"], p=[0.7, 0.15, 0.15]))]
        vkorc1 = [str(rng.choice(["-1639G>A_GG", "-1639G>A_GA", "-1639G>A_AA"], p=[0.45, 0.35, 0.20]))]
        cyp2c9 = [str(rng.choice(["*1", "*2", "*3"], p=[0.7, 0.18, 0.12]))]

        n_meds = int(rng.poisson(2.5))
        n_adr = int(rng.binomial(3, 0.12 if pheno != "poor" else 0.35))
        conditions: list[str] = []
        if rng.random() < (0.08 + 0.003 * max(0, age - 50)):
            conditions.append("liver_disease")
        if rng.random() < (0.08 + 0.003 * max(0, age - 50)):
            conditions.append("kidney_disease")
        if rng.random() < 0.18:
            conditions.append("diabetes")

        # Continuous latent therapeutic efficacy score (biologically grounded)
        score = 0.65
        if pheno == "poor":
            score -= 0.45
        elif pheno == "intermediate":
            score -= 0.15
        elif pheno == "normal":
            score += 0.20
        elif pheno == "rapid":
            score += 0.08
        else:  # ultrarapid
            score -= 0.12

        # CPIC gene-drug interaction penalties
        if drug_cls == "opioid" and any(a in cyp2d6 for a in ("*3", "*4", "*5")):
            score -= 0.55
        if drug_cls == "antiplatelet" and any(a in cyp2c19 for a in ("*2", "*3")):
            score -= 0.50
        if drug_cls == "statin" and any(a in slco1b1 for a in ("*5", "*15")):
            score -= 0.40
        if drug_cls == "anticoagulant" and ("-1639G>A_AA" in vkorc1 or "*3" in cyp2c9):
            score -= 0.35

        # Clinical covariates
        if "liver_disease" in conditions:
            score -= 0.25
        if "kidney_disease" in conditions:
            score -= 0.20
        score -= 0.04 * max(0, n_meds - 3)
        score -= 0.15 * n_adr
        score -= 0.004 * max(0, age - 60)
        score += float(rng.normal(0.0, 0.22))

        if score < 0.10:
            y = 0  # poor_response
        elif score < 0.50:
            y = 1  # partial_response
        elif score < 0.85:
            y = 2  # good_response
        else:
            y = 3  # excellent_response

        records.append(
            {
                "genetic_profile": {
                    "CYP2D6": cyp2d6,
                    "CYP2C19": cyp2c19,
                    "CYP3A4": ["*1"],
                    "CYP2C9": cyp2c9,
                    "VKORC1": vkorc1,
                    "DPYD": ["*1"],
                    "TPMT": ["*1"],
                    "UGT1A1": ["*1"],
                    "SLCO1B1": slco1b1,
                    "HLA-B": ["*57:01_neg"],
                },
                "metabolizer_phenotype": pheno,
                "demographics": {
                    "age": age,
                    "weight_kg": round(weight, 1),
                    "height_cm": round(height, 1),
                    "bmi": bmi,
                },
                "drug": {
                    "name": drug_cls,
                    "drug_class": drug_cls,
                    "dosage_mg": float(rng.uniform(10.0, 200.0)),
                    "max_dosage_mg": 400.0,
                },
                "medical_history": {
                    "num_current_medications": n_meds,
                    "num_allergies": int(rng.binomial(2, 0.1)),
                    "num_adverse_reactions": n_adr,
                    "conditions": conditions,
                    "pregnant": False,
                    "age": age,
                },
            }
        )
        labels[i] = y

    return records, labels


class DrugResponseModel:
    """Optimized drug response prediction model.

    Design choices for sub-100ms latency:
    - GradientBoosting with limited depth and estimators
    - Pre-allocated prediction arrays
    - Model warm-up to trigger JIT/cache population
    - Cached feature processor
    """

    def __init__(self, model_version: str = "1.0.0") -> None:
        self.model_version = model_version
        self.feature_processor = FeatureProcessor()
        self._model: Pipeline | None = None
        self._is_warmed_up = False
        self._warmup_array: npt.NDArray[np.float32] | None = None
        self._feature_names: list[str] = []
        self._prediction_buffer = np.zeros(len(RESPONSE_CLASSES), dtype=np.float64)
        self.evaluation_metrics: dict[str, float] = {}

    @property
    def is_loaded(self) -> bool:
        """Whether the model is loaded and ready for inference."""
        return self._model is not None

    def train(
        self,
        X: npt.NDArray[np.float32],
        y: npt.NDArray[np.int64],
        random_state: int = 42,
    ) -> dict[str, float]:
        """Train and calibrate on a leakage-free train/calibration/test split."""
        X_trainval, X_test, y_trainval, y_test = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=random_state
        )
        X_train, X_cal, y_train, y_cal = train_test_split(
            X_trainval, y_trainval, test_size=0.20, stratify=y_trainval, random_state=random_state
        )

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_cal_s = scaler.transform(X_cal)
        X_test_s = scaler.transform(X_test)

        base_classifier = GradientBoostingClassifier(
            n_estimators=60,
            max_depth=4,
            learning_rate=0.08,
            subsample=0.8,
            min_samples_leaf=10,
            max_features="sqrt",
            random_state=random_state,
        )
        base_classifier.fit(X_train_s, y_train)

        # Held-out sigmoid probability calibration (zero calibration leakage)
        if FrozenEstimator is not None:
            calibrated = CalibratedClassifierCV(
                FrozenEstimator(base_classifier),
                method="sigmoid",
            )
            calibrated.fit(X_cal_s, y_cal)
        else:  # pragma: no cover
            calibrated = CalibratedClassifierCV(base_classifier, cv=3, method="sigmoid")
            calibrated.fit(X_trainval, y_trainval)

        self._model = Pipeline([("scaler", scaler), ("classifier", calibrated)])
        self._feature_names = self.feature_processor.get_feature_names()

        # Evaluate honestly on untouched test split
        raw_probs = base_classifier.predict_proba(X_test_s)
        cal_probs = calibrated.predict_proba(X_test_s)
        y_pred = np.argmax(cal_probs, axis=1)

        def _brier_ece(probs: npt.NDArray[np.float64]) -> tuple[float, float]:
            n = len(y_test)
            one_hot = np.zeros_like(probs)
            one_hot[np.arange(n), y_test] = 1.0
            brier = float(np.mean(np.sum((probs - one_hot) ** 2, axis=1)))
            confs = np.max(probs, axis=1)
            preds = np.argmax(probs, axis=1)
            accs = (preds == y_test).astype(np.float64)
            edges = np.linspace(0.0, 1.0, 11)
            ece = 0.0
            for b in range(10):
                lo, hi = edges[b], edges[b + 1]
                mask = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
                if np.any(mask):
                    ece += (np.sum(mask) / n) * abs(float(np.mean(accs[mask])) - float(np.mean(confs[mask])))
            return brier, float(ece)

        raw_brier, raw_ece = _brier_ece(raw_probs)
        cal_brier, cal_ece = _brier_ece(cal_probs)

        self.evaluation_metrics = {
            "test_accuracy": round(float(np.mean(y_pred == y_test)), 4),
            "test_f1_macro": round(float(f1_score(y_test, y_pred, average="macro")), 4),
            "test_quadratic_weighted_kappa": round(
                float(cohen_kappa_score(y_test, y_pred, weights="quadratic")), 4
            ),
            "uncalibrated_brier": round(raw_brier, 4),
            "calibrated_brier": round(cal_brier, 4),
            "uncalibrated_ece": round(raw_ece, 4),
            "calibrated_ece": round(cal_ece, 4),
            "n_train": float(len(y_train)),
            "n_calibration": float(len(y_cal)),
            "n_test": float(len(y_test)),
        }
        return self.evaluation_metrics

    def build_default_model(self) -> None:
        """Build and train a default model on a CPIC/PharmGKB-aligned cohort."""
        logger.info("building_default_model", version=self.model_version)
        records, y = generate_pharmacogenomic_cohort(n_samples=2000, random_state=42)
        X = self.feature_processor.process_batch(records)
        metrics = self.train(X, y, random_state=42)
        logger.info(
            "default_model_built",
            n_features=X.shape[1],
            n_classes=len(RESPONSE_CLASSES),
            **metrics,
        )

    def warm_up(self) -> float:
        """Pre-warm the model to minimize cold-start latency.

        Returns the warm-up inference time in milliseconds.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded. Call build_default_model() or load() first.")

        logger.info("model_warmup_starting")

        # Pre-allocate warmup array matching expected input shape
        n_features = self.feature_processor.feature_dimension
        self._warmup_array = np.zeros((1, n_features), dtype=np.float32)

        # Run several warmup predictions to populate CPU caches
        warmup_times: list[float] = []
        for _ in range(10):
            start = time.perf_counter()
            self._model.predict_proba(self._warmup_array)
            elapsed = (time.perf_counter() - start) * 1000
            warmup_times.append(elapsed)

        self._is_warmed_up = True
        avg_warmup_ms = sum(warmup_times) / len(warmup_times)
        p99_warmup_ms = sorted(warmup_times)[int(len(warmup_times) * 0.99)]

        logger.info(
            "model_warmup_complete",
            avg_ms=round(avg_warmup_ms, 3),
            p99_ms=round(p99_warmup_ms, 3),
        )
        return avg_warmup_ms

    def predict(self, patient_data: dict[str, Any]) -> PredictionResult:
        """Make a single prediction with confidence intervals.

        Target: <50ms p99 latency.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded")

        start = time.perf_counter()

        # Feature extraction (<2ms target)
        features = self.feature_processor.process_single(patient_data)
        features_2d = features.reshape(1, -1)

        # Model inference (<5ms target for GBT with 50 trees)
        probabilities = self._model.predict_proba(features_2d)[0]

        # Post-processing (<1ms)
        predicted_class_idx = int(np.argmax(probabilities))
        predicted_class = RESPONSE_CLASSES[predicted_class_idx]
        response_prob = float(probabilities[predicted_class_idx])

        # Confidence interval via consistent Wilson score interval
        ci_lower, ci_upper = _wilson_ci(response_prob)

        # Risk level based on probability of good/excellent response
        good_response_prob = float(probabilities[2] + probabilities[3])
        risk_level = _classify_risk(good_response_prob)

        # Top feature importances (unwrap FrozenEstimator if present)
        feature_importance: dict[str, float] = {}
        clf_step = self._model.named_steps.get("classifier", None)
        estimator = getattr(clf_step, "estimator", None)
        if estimator is not None and hasattr(estimator, "estimator"):
            estimator = estimator.estimator
        if estimator is not None and hasattr(estimator, "feature_importances_"):
            importances = estimator.feature_importances_
            top_indices = np.argsort(importances)[-5:][::-1]
            for idx in top_indices:
                if idx < len(self._feature_names):
                    feature_importance[self._feature_names[idx]] = round(
                        float(importances[idx]), 4
                    )

        elapsed_ms = (time.perf_counter() - start) * 1000

        return PredictionResult(
            response_probability=round(response_prob, 4),
            confidence_lower=round(ci_lower, 4),
            confidence_upper=round(ci_upper, 4),
            predicted_class=predicted_class,
            risk_level=risk_level,
            inference_time_ms=round(elapsed_ms, 3),
            model_version=self.model_version,
            feature_importance=feature_importance,
        )

    def predict_batch(self, patient_records: list[dict[str, Any]]) -> BatchPredictionResult:
        """Batch prediction for multiple patients.

        Uses vectorized operations where possible.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded")

        start = time.perf_counter()

        # Batch feature processing
        feature_matrix = self.feature_processor.process_batch(patient_records)

        # Batch inference
        probabilities = self._model.predict_proba(feature_matrix)

        # Post-process each prediction
        predictions: list[PredictionResult] = []
        for i in range(len(patient_records)):
            probs = probabilities[i]
            predicted_class_idx = int(np.argmax(probs))
            predicted_class = RESPONSE_CLASSES[predicted_class_idx]
            response_prob = float(probs[predicted_class_idx])

            # Consistent Wilson CI matching predict()
            ci_lower, ci_upper = _wilson_ci(response_prob)

            good_response_prob = float(probs[2] + probs[3])
            risk_level = _classify_risk(good_response_prob)

            predictions.append(
                PredictionResult(
                    response_probability=round(response_prob, 4),
                    confidence_lower=round(ci_lower, 4),
                    confidence_upper=round(ci_upper, 4),
                    predicted_class=predicted_class,
                    risk_level=risk_level,
                    inference_time_ms=0.0,  # individual timing not meaningful in batch
                    model_version=self.model_version,
                )
            )

        total_ms = (time.perf_counter() - start) * 1000
        avg_ms = total_ms / len(patient_records) if patient_records else 0.0

        return BatchPredictionResult(
            predictions=predictions,
            total_inference_time_ms=round(total_ms, 3),
            avg_inference_time_ms=round(avg_ms, 3),
            model_version=self.model_version,
        )

    def save(self, path: str | Path) -> None:
        """Save model to disk."""
        if self._model is None:
            raise RuntimeError("No model to save")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {
                "model": self._model,
                "version": self.model_version,
                "feature_names": self._feature_names,
            },
            path,
        )
        logger.info("model_saved", path=str(path), version=self.model_version)

    def load(self, path: str | Path) -> None:
        """Load model from disk."""
        path = Path(path)
        data = joblib.load(path)
        self._model = data["model"]
        self.model_version = data["version"]
        self._feature_names = data.get("feature_names", [])
        logger.info("model_loaded", path=str(path), version=self.model_version)

    def benchmark(self, n_iterations: int = 1000) -> dict[str, float]:
        """Benchmark inference latency.

        Returns p50, p95, p99 latency in milliseconds.
        """
        if self._model is None:
            raise RuntimeError("Model not loaded")

        n_features = self.feature_processor.feature_dimension
        test_input = np.random.randn(1, n_features).astype(np.float32)

        latencies: list[float] = []
        for _ in range(n_iterations):
            start = time.perf_counter()
            self._model.predict_proba(test_input)
            elapsed = (time.perf_counter() - start) * 1000
            latencies.append(elapsed)

        latencies.sort()
        results = {
            "p50_ms": latencies[int(n_iterations * 0.50)],
            "p95_ms": latencies[int(n_iterations * 0.95)],
            "p99_ms": latencies[int(n_iterations * 0.99)],
            "min_ms": latencies[0],
            "max_ms": latencies[-1],
            "mean_ms": sum(latencies) / len(latencies),
            "iterations": float(n_iterations),
        }

        logger.info("benchmark_complete", **{k: round(v, 3) for k, v in results.items()})
        return results
