"""Train a wine-cultivar classifier and save it with metadata for the API.

Runs during `docker build`, so the trained model is baked into the image and
every backend pod serves exactly the same model.
"""
import json
from pathlib import Path

import joblib
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

ARTIFACT_DIR = Path(__file__).parent / "model"
RANDOM_STATE = 42

CULTIVARS = ["Cultivar A", "Cultivar B", "Cultivar C"]

FEATURE_LABELS = {
    "alcohol": "Alcohol (%)",
    "malic_acid": "Malic acid",
    "ash": "Ash",
    "alcalinity_of_ash": "Alkalinity of ash",
    "magnesium": "Magnesium",
    "total_phenols": "Total phenols",
    "flavanoids": "Flavanoids",
    "nonflavanoid_phenols": "Non-flavanoid phenols",
    "proanthocyanins": "Proanthocyanins",
    "color_intensity": "Color intensity",
    "hue": "Hue",
    "od280/od315_of_diluted_wines": "OD280/OD315 ratio",
    "proline": "Proline",
}


def main() -> None:
    data = load_wine()
    X_train, X_test, y_train, y_test = train_test_split(
        data.data,
        data.target,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=data.target,
    )

    model = RandomForestClassifier(
        n_estimators=150, max_depth=6, random_state=RANDOM_STATE
    )
    model.fit(X_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(X_test))

    features = [
        {
            "name": name,
            "label": FEATURE_LABELS[name],
            "min": round(float(X_train[:, i].min()), 3),
            "max": round(float(X_train[:, i].max()), 3),
            "importance": round(float(model.feature_importances_[i]), 4),
        }
        for i, name in enumerate(data.feature_names)
    ]

    # Held-out rows the model never trained on, for the "Load sample" buttons.
    test_samples = [
        {"features": [round(float(v), 3) for v in row], "label": int(label)}
        for row, label in zip(X_test, y_test)
    ]

    metadata = {
        "dataset": "UCI Wine (scikit-learn load_wine)",
        "model": "Random forest (150 trees, max depth 6)",
        "test_accuracy": round(float(accuracy), 4),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "classes": CULTIVARS,
        "features": features,
        "test_samples": test_samples,
    }

    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(model, ARTIFACT_DIR / "model.joblib")
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved model to {ARTIFACT_DIR} (test accuracy: {accuracy:.3f})")


if __name__ == "__main__":
    main()
