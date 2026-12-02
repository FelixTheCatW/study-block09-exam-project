import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42
TARGET = "log_gap"
REG_FEATURES = ["wiki", "hour", "weekday", "comment_len", "is_anon",
                "page_links", "page_sections", "page_words", "size_before"]
BASELINE = "DummyRegressor_mean_baseline"


class RegressionDataset:
    def __init__(self, frame: pd.DataFrame):
        self.frame = frame

    def labelled(self) -> pd.DataFrame:
        frame = self.frame.assign(ts=pd.to_datetime(self.frame["ts"], utc=True))
        frame = frame.sort_values(["page_id", "ts"])
        frame["gap_hours"] = ((frame.groupby("page_id")["ts"].shift(-1) - frame["ts"])
                              .dt.total_seconds() / 3600)
        frame = frame.dropna(subset=["gap_hours"])
        frame["size_before"] = (frame["size"] - frame["delta"]).clip(lower=0)
        frame["log_gap"] = np.log1p(frame["gap_hours"])
        return frame


class RegressionExperiment:
    def __init__(self, frame: pd.DataFrame):
        self.data = RegressionDataset(frame).labelled()

    def run(self) -> dict:
        features = self.data[REG_FEATURES]
        target = self.data[TARGET]
        x_train, x_test, y_train, y_test = train_test_split(
            features, target, test_size=0.2, random_state=RANDOM_STATE)
        preprocessor = self._preprocessor(features)
        baseline = SkPipeline([("preprocessor", preprocessor),
                               ("model", DummyRegressor(strategy="mean"))])
        baseline.fit(x_train, y_train)
        rows = [self._row(BASELINE, None, np.nan, baseline, x_test, y_test)]
        estimators = {}
        for name, config in self._configs().items():
            search = GridSearchCV(
                SkPipeline([("preprocessor", preprocessor), ("model", config["model"])]),
                param_grid=config["params"], scoring="neg_root_mean_squared_error",
                cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
                n_jobs=-1, refit=True)
            search.fit(x_train, y_train)
            estimators[name] = search.best_estimator_
            rows.append(self._row(name, search.best_params_, -search.best_score_,
                                  search.best_estimator_, x_test, y_test))
        table = pd.DataFrame(rows).sort_values("test_RMSE").reset_index(drop=True)
        best_name = str(table.iloc[0]["model_name"])
        if best_name == BASELINE:
            raise AssertionError("baseline оказался лучшей моделью: проверьте признаки и цель")
        best = baseline if best_name == BASELINE else estimators[best_name]
        predictions = best.predict(x_test)
        check = pd.DataFrame({"y_true": y_test.to_numpy(), "y_pred": predictions})
        check["absolute_error"] = (check["y_true"] - check["y_pred"]).abs()
        errors = x_test.assign(y_true=y_test.to_numpy(), y_pred=predictions)
        errors["absolute_error"] = (errors["y_true"] - errors["y_pred"]).abs()
        return {"table": table, "best_name": best_name, "best": best,
                "predictions": check, "errors": errors.sort_values("absolute_error", ascending=False),
                "importance": self._importance(best), "rows": len(self.data),
                "pages": int(self.data["page_id"].nunique())}

    def _row(self, name: str, params, cv_rmse: float, model, x_test, y_test) -> dict:
        predictions = model.predict(x_test)
        metrics = self._metrics(y_test, predictions)
        return {"model_name": name, "best_cv_rmse": cv_rmse, "best_params": params,
                "test_MAE": metrics["MAE"], "test_RMSE": metrics["RMSE"],
                "test_R2": metrics["R2"], "test_MAE_hours": metrics["MAE_hours"]}

    def _metrics(self, y_true, y_pred) -> dict:
        return {"MAE": float(mean_absolute_error(y_true, y_pred)),
                "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
                "R2": float(r2_score(y_true, y_pred)),
                "MAE_hours": float(np.abs(np.expm1(y_true) - np.expm1(y_pred)).mean())}

    def _preprocessor(self, features: pd.DataFrame) -> ColumnTransformer:
        numeric = features.select_dtypes(include=["int64", "float64"]).columns.tolist()
        categorical = features.select_dtypes(include=["str", "object", "category"]).columns.tolist()
        return ColumnTransformer([
            ("num", SkPipeline([("imputer", SimpleImputer(strategy="median")),
                                ("scaler", StandardScaler())]), numeric),
            ("cat", SkPipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical)])

    def _importance(self, model) -> pd.DataFrame:
        estimator = model.named_steps["model"]
        if not hasattr(estimator, "feature_importances_"):
            return pd.DataFrame(columns=["feature", "importance"])
        names = model.named_steps["preprocessor"].get_feature_names_out()
        return pd.DataFrame({"feature": names, "importance": estimator.feature_importances_}) \
            .sort_values("importance", ascending=False).reset_index(drop=True)

    def _configs(self) -> dict:
        return {
            "LinearRegression": {"model": LinearRegression(), "params": {}},
            "Ridge": {"model": Ridge(random_state=RANDOM_STATE),
                      "params": {"model__alpha": [0.1, 1.0, 10.0]}},
            "Lasso": {"model": Lasso(random_state=RANDOM_STATE, max_iter=5000),
                      "params": {"model__alpha": [0.001, 0.01, 0.1]}},
            "KNeighborsRegressor": {"model": KNeighborsRegressor(),
                                    "params": {"model__n_neighbors": [3, 5, 9],
                                               "model__weights": ["uniform", "distance"]}},
            "DecisionTreeRegressor": {"model": DecisionTreeRegressor(random_state=RANDOM_STATE),
                                      "params": {"model__max_depth": [3, 5, 8, None],
                                                 "model__min_samples_leaf": [1, 5, 20]}},
            "RandomForestRegressor": {"model": RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
                                      "params": {"model__n_estimators": [80, 150],
                                                 "model__max_depth": [8, None],
                                                 "model__min_samples_leaf": [1, 5]}},
            "GradientBoostingRegressor": {"model": GradientBoostingRegressor(random_state=RANDOM_STATE),
                                          "params": {"model__n_estimators": [80, 150],
                                                     "model__learning_rate": [0.05, 0.10],
                                                     "model__max_depth": [2, 3]}},
            "HistGradientBoostingRegressor": {"model": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
                                              "params": {"model__learning_rate": [0.05, 0.10],
                                                         "model__max_iter": [100, 200],
                                                         "model__max_leaf_nodes": [15, 31]}},
        }
