import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.utils import resample
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_FILE = "holidays_events.csv"
MODEL_FILE = "holidays_ann_model.pkl"
PREPROCESSOR_FILE = "holidays_preprocessor.pkl"


def prepare_features(data):
    data = data.copy()
    dates = pd.to_datetime(data["date"], errors="coerce")
    data["year"] = dates.dt.year
    data["month"] = dates.dt.month
    data["day"] = dates.dt.day
    data["day_of_week"] = dates.dt.dayofweek
    return data[["year", "month", "day", "day_of_week", "type", "locale", "locale_name", "description"]]


def main():
    df = pd.read_csv(DATA_FILE)
    X = prepare_features(df)
    y = df["transferred"].astype(bool)

    numeric_features = ["year", "month", "day", "day_of_week"]
    categorical_features = ["type", "locale", "locale_name", "description"]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    X_train_ready = preprocessor.fit_transform(X_train)
    X_test_ready = preprocessor.transform(X_test)

    # Balance only the training data; keep the test data unchanged for evaluation.
    train_data = pd.DataFrame(X_train_ready.toarray() if hasattr(X_train_ready, "toarray") else X_train_ready)
    train_data["target"] = y_train.to_numpy()
    majority = train_data[train_data["target"] == False]
    minority = train_data[train_data["target"] == True]
    minority_upsampled = resample(
        minority, replace=True, n_samples=len(majority), random_state=42
    )
    balanced_train = pd.concat([majority, minority_upsampled], ignore_index=True)
    X_train_balanced = balanced_train.drop(columns=["target"]).to_numpy()
    y_train_balanced = balanced_train["target"].astype(bool)

    model = MLPClassifier(
        hidden_layer_sizes=(16, 8),
        activation="relu",
        solver="adam",
        max_iter=100,
        random_state=42,
        early_stopping=False
    )
    model.fit(X_train_balanced, y_train_balanced)

    predictions = model.predict(X_test_ready)
    print("Test accuracy:", round(accuracy_score(y_test, predictions), 4))
    print("\nClassification report:\n", classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:\n", confusion_matrix(y_test, predictions))
    print("\nTarget distribution:\n", y.value_counts())

    joblib.dump(model, MODEL_FILE)
    joblib.dump(preprocessor, PREPROCESSOR_FILE)
    print(f"\nSaved {MODEL_FILE} and {PREPROCESSOR_FILE}")


if __name__ == "__main__":
    main()
