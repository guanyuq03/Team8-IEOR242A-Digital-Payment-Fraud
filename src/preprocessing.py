import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.preprocessing import FunctionTransformer


def convert_to_string(X):
    """
    Convert categorical features to strings
    and replace missing values with 'Missing'.
    """
    return pd.DataFrame(X).astype("string").fillna("Missing").astype(str)


def build_preprocessor(
    numeric_features,
    categorical_features,
    scale_numeric=False
):
    """
    Build a preprocessing pipeline for fraud classification.
    """

    # Numerical features
    numeric_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    numeric_pipeline = Pipeline(numeric_steps)

    # Categorical features
    categorical_pipeline = Pipeline([
        (
            "to_string",
            FunctionTransformer(convert_to_string)
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])

    # Combine numerical and categorical transformations
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline, categorical_features)
    ])

    return preprocessor