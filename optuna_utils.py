from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

def create_objective(preprocessor, X_train, y_train):
    def objective(trial):

        model_name = trial.suggest_categorical(
            "model",
            ["logreg", "random_forest", "xgboost", "lightgbm"]
        )

        if model_name == "logreg":
            model = LogisticRegression(
                C=trial.suggest_float("logreg_C", 1e-3, 10, log=True),
                solver="lbfgs",
                max_iter=2000,
                n_jobs=-1
            )

        elif model_name == "random_forest":
            model = RandomForestClassifier(
                n_estimators=trial.suggest_int("rf_n_estimators", 100, 500),
                max_depth=trial.suggest_int("rf_max_depth", 5, 40),
                min_samples_split=trial.suggest_int("rf_min_samples_split", 2, 20),
                min_samples_leaf=trial.suggest_int("rf_min_samples_leaf", 1, 10),
                n_jobs=-1,
                random_state=42
            )

        elif model_name == "xgboost":
            model = XGBClassifier(
                n_estimators=trial.suggest_int("xgb_n_estimators", 100, 500),
                max_depth=trial.suggest_int("xgb_max_depth", 3, 12),
                learning_rate=trial.suggest_float("xgb_lr", 0.01, 0.3, log=True),
                subsample=trial.suggest_float("xgb_subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("xgb_colsample", 0.6, 1.0),
                objective="multi:softprob",
                eval_metric="mlogloss",
                tree_method="hist",
                n_jobs=-1,
                random_state=42
            )

        elif model_name == "lightgbm":
            model = LGBMClassifier(
                n_estimators=trial.suggest_int("lgb_n_estimators", 100, 500),
                num_leaves=trial.suggest_int("lgb_num_leaves", 20, 150),
                max_depth=trial.suggest_int("lgb_max_depth", 3, 15),
                learning_rate=trial.suggest_float("lgb_lr", 0.01, 0.3, log=True),
                subsample=trial.suggest_float("lgb_subsample", 0.6, 1.0),
                colsample_bytree=trial.suggest_float("lgb_colsample", 0.6, 1.0),
                random_state=42,
                n_jobs=-1
            )

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        score = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=3,
            scoring="f1_weighted",
            n_jobs=-1
        ).mean()

        return score

    return objective



def build_best_model(params, model_name):

    if model_name == "logreg":
        return LogisticRegression(
            C=params["logreg_C"],
            max_iter=2000,
            n_jobs=-1
        )

    if model_name == "random_forest":
        return RandomForestClassifier(
            n_estimators=params["rf_n_estimators"],
            max_depth=params["rf_max_depth"],
            min_samples_split=params["rf_min_samples_split"],
            min_samples_leaf=params["rf_min_samples_leaf"],
            n_jobs=-1,
            random_state=42
        )

    if model_name == "xgboost":
        return XGBClassifier(
            n_estimators=params["xgb_n_estimators"],
            max_depth=params["xgb_max_depth"],
            learning_rate=params["xgb_lr"],
            subsample=params["xgb_subsample"],
            colsample_bytree=params["xgb_colsample"],
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            n_jobs=-1,
            random_state=42
        )

    if model_name == "lightgbm":
        return LGBMClassifier(
            n_estimators=params["lgb_n_estimators"],
            num_leaves=params["lgb_num_leaves"],
            max_depth=params["lgb_max_depth"],
            learning_rate=params["lgb_lr"],
            subsample=params["lgb_subsample"],
            colsample_bytree=params["lgb_colsample"],
            random_state=42,
            n_jobs=-1
        )