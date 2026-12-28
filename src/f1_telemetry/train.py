"""Train, benchmark, calibrate, and persist F1 race & qualifying prediction models."""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from scipy.optimize import minimize_scalar
from scipy.stats import spearmanr
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    DATA_DIR,
    METADATA_PATH,
    METRICS_PATH,
    MODELS_DIR,
    POST_QUALI_FEATURES,
    PRE_QUALI_FEATURES,
    PRE_QUALI_MODELS_DIR,
    QUALI_Q3_FEATURES,
    TEST_YEARS,
    resolve_features_path,
)
from .features import enrich_features
from .modeling import (
    BlendedClassifier,
    BlendedRegressor,
    DeltaQ3Regressor,
    race_softmax,
)

warnings.filterwarnings("ignore")


def time_split(df: pd.DataFrame, test_years: int = TEST_YEARS, min_train_rows: int = 500):
    years = sorted(df["year"].unique())
    cutoff_year = int(years[-test_years])
    train = df[df["year"] < cutoff_year].copy()
    test = df[df["year"] >= cutoff_year].copy()
    if len(train) <= min_train_rows:
        raise ValueError(f"Not enough training data ({len(train)}) before cutoff {cutoff_year}.")
    return train, test, cutoff_year


def _make_regressors(loss: str = "rmse") -> dict[str, object]:
    lgb_obj = "regression_l1" if loss == "mae" else "regression"
    cat_loss = "MAE" if loss == "mae" else "RMSE"
    xgb_obj = "reg:pseudohubererror" if loss == "mae" else "reg:squarederror"

    return {
        "Ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0)),
        "RandomForest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=5, random_state=42, n_jobs=-1),
        ),
        "HistGB": HistGradientBoostingRegressor(
            max_iter=450,
            max_depth=6,
            learning_rate=0.035,
            min_samples_leaf=25,
            l2_regularization=2.0,
            loss="absolute_error" if loss == "mae" else "squared_error",
            random_state=42,
        ),
        "LightGBM": lgb.LGBMRegressor(
            objective=lgb_obj,
            n_estimators=600,
            learning_rate=0.025,
            num_leaves=31,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=3.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ),
        "XGBoost": xgb.XGBRegressor(
            objective=xgb_obj,
            n_estimators=600,
            learning_rate=0.025,
            max_depth=5,
            min_child_weight=15,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=3.0,
            random_state=42,
            n_jobs=-1,
        ),
        "CatBoost": CatBoostRegressor(
            loss_function=cat_loss,
            iterations=750,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=6.0,
            random_seed=42,
            allow_writing_files=False,
            verbose=0,
        ),
    }


def _make_classifiers() -> dict[str, object]:
    return {
        "LogisticRegression": make_pipeline(
            SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000)
        ),
        "RandomForest": make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=42, n_jobs=-1),
        ),
        "HistGB": HistGradientBoostingClassifier(
            max_iter=450,
            max_depth=5,
            learning_rate=0.03,
            min_samples_leaf=25,
            l2_regularization=2.0,
            random_state=42,
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=550,
            learning_rate=0.025,
            num_leaves=23,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=3.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=550,
            learning_rate=0.025,
            max_depth=4,
            min_child_weight=15,
            subsample=0.8,
            colsample_bytree=0.75,
            reg_alpha=1.0,
            reg_lambda=3.0,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=700,
            learning_rate=0.03,
            depth=5,
            l2_leaf_reg=6.0,
            random_seed=42,
            allow_writing_files=False,
            verbose=0,
        ),
    }


def _fit_blend_regressor(
    Xtr: pd.DataFrame, ytr: pd.Series, target_kind: str, loss: str = "rmse"
) -> BlendedRegressor:
    pool = _make_regressors(loss=loss)
    chosen = []
    for name, weight in [("LightGBM", 1.0), ("XGBoost", 1.0), ("CatBoost", 1.2)]:
        est = pool[name]
        est.fit(Xtr, ytr)
        chosen.append((name, weight, est))
    return BlendedRegressor(chosen, target_kind=target_kind)


def _fit_blend_classifier(
    Xtr: pd.DataFrame, ytr: pd.Series, temperature: float = 1.0
) -> BlendedClassifier:
    pool = _make_classifiers()
    chosen = []
    for name, weight in [("LightGBM", 1.0), ("XGBoost", 1.0), ("CatBoost", 1.1)]:
        est = pool[name]
        est.fit(Xtr, ytr)
        chosen.append((name, weight, est))
    return BlendedClassifier(chosen, temperature=temperature)


def _tune_win_temperature(train_df: pd.DataFrame, features: list[str]) -> float:
    """Tune race-softmax temperature on the final 3 seasons INSIDE the training split."""
    max_tr_year = int(train_df["year"].max())
    val_cutoff = max_tr_year - 2
    sub_tr = train_df[train_df["year"] < val_cutoff]
    sub_val = train_df[train_df["year"] >= val_cutoff]
    if len(sub_tr) < 500 or len(sub_val) < 100:
        return 1.0
    clf = _fit_blend_classifier(sub_tr[features], sub_tr["win"], temperature=1.0)
    raw_p = clf.predict_raw_proba(sub_val[features])
    logits = np.log(raw_p / (1.0 - raw_p))
    res = minimize_scalar(
        lambda t: log_loss(
            sub_val["win"],
            race_softmax(logits, sub_val["raceId"].values, temp=t, target_sum=1.0),
        ),
        bounds=(0.4, 2.5),
        method="bounded",
    )
    return float(res.x)


def evaluate_race_level(
    test_df: pd.DataFrame, pred_pos: np.ndarray, prob_pod: np.ndarray, prob_win: np.ndarray
) -> dict[str, float]:
    tmp = test_df[["raceId", "driverId", "positionOrder"]].copy()
    tmp["pred_pos"] = pred_pos
    tmp["prob_pod"] = prob_pod
    tmp["prob_win"] = prob_win

    spearmans, top1, top3, top10 = [], [], [], []
    for _, grp in tmp.groupby("raceId"):
        rho = spearmanr(grp["positionOrder"], grp["pred_pos"]).statistic
        if np.isfinite(rho):
            spearmans.append(float(rho))
        top1.append(float(grp.loc[grp["prob_win"].idxmax(), "positionOrder"] == 1))
        pred_t3 = set(grp.nlargest(3, "prob_pod")["driverId"])
        true_t3 = set(grp[grp["positionOrder"] <= 3]["driverId"])
        top3.append(len(pred_t3 & true_t3) / 3.0)
        pred_t10 = set(grp.nsmallest(10, "pred_pos")["driverId"])
        true_t10 = set(grp[grp["positionOrder"] <= 10]["driverId"])
        top10.append(len(pred_t10 & true_t10) / 10.0)

    return {
        "races_evaluated": int(len(top1)),
        "spearman_rank_corr": round(float(np.mean(spearmans)), 4),
        "winner_top1_acc": round(float(np.mean(top1)), 4),
        "podium_top3_overlap": round(float(np.mean(top3)), 4),
        "points_top10_overlap": round(float(np.mean(top10)), 4),
    }


def benchmark_models(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> dict:
    """Benchmark linear/RF/GBDT baselines vs Ensemble on strict chronological holdout."""
    Xtr, Xte = train[features], test[features]
    results = {"finish_position": {}, "points": {}, "podium": {}, "win": {}}

    # Finish position (predict finish_pct, convert to 1..field_size)
    reg_pool = _make_regressors(loss="rmse")
    fs_te = test["field_size"].values
    ens_preds = []
    for name, est in reg_pool.items():
        est.fit(Xtr, train["finish_pct"])
        pred_pos = 1.0 + np.clip(est.predict(Xte), 0.0, 1.0) * np.maximum(fs_te - 1.0, 1.0)
        results["finish_position"][name] = {
            "mae": round(float(mean_absolute_error(test["positionOrder"], pred_pos)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(test["positionOrder"], pred_pos))), 4),
            "r2": round(float(r2_score(test["positionOrder"], pred_pos)), 4),
        }
        if name in ("LightGBM", "XGBoost", "CatBoost"):
            w = 1.2 if name == "CatBoost" else 1.0
            ens_preds.append((w, pred_pos))
    pos_blend = sum(w * p for w, p in ens_preds) / sum(w for w, _ in ens_preds)
    results["finish_position"]["Ensemble"] = {
        "mae": round(float(mean_absolute_error(test["positionOrder"], pos_blend)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(test["positionOrder"], pos_blend))), 4),
        "r2": round(float(r2_score(test["positionOrder"], pos_blend)), 4),
    }

    # Points (predict points_modern, clip [0, 26])
    pts_pool = _make_regressors(loss="rmse")
    pts_ens = []
    for name, est in pts_pool.items():
        est.fit(Xtr, train["points_modern"])
        pred_pts = np.clip(est.predict(Xte), 0.0, 26.0)
        results["points"][name] = {
            "mae": round(float(mean_absolute_error(test["points"], pred_pts)), 4),
            "rmse": round(float(np.sqrt(mean_squared_error(test["points"], pred_pts))), 4),
            "r2": round(float(r2_score(test["points"], pred_pts)), 4),
        }
        if name in ("LightGBM", "XGBoost", "CatBoost"):
            w = 1.2 if name == "CatBoost" else 1.0
            pts_ens.append((w, pred_pts))
    pts_blend = sum(w * p for w, p in pts_ens) / sum(w for w, _ in pts_ens)
    results["points"]["Ensemble"] = {
        "mae": round(float(mean_absolute_error(test["points"], pts_blend)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(test["points"], pts_blend))), 4),
        "r2": round(float(r2_score(test["points"], pts_blend)), 4),
    }

    # Classifiers: podium & win
    win_temp = _tune_win_temperature(train, features)
    race_probs = {}
    for target in ("podium", "win"):
        clf_pool = _make_classifiers()
        clf_ens = []
        for name, est in clf_pool.items():
            est.fit(Xtr, train[target])
            prob = np.clip(est.predict_proba(Xte)[:, 1], 1e-6, 1.0 - 1e-6)
            results[target][name] = {
                "roc_auc": round(float(roc_auc_score(test[target], prob)), 4),
                "pr_auc": round(float(average_precision_score(test[target], prob)), 4),
                "log_loss": round(float(log_loss(test[target], prob)), 4),
                "brier": round(float(brier_score_loss(test[target], prob)), 4),
            }
            if name in ("LightGBM", "XGBoost", "CatBoost"):
                w = 1.1 if name == "CatBoost" else 1.0
                clf_ens.append((w, est))

        ens_clf = BlendedClassifier(
            [(n, w, e) for (n, (w, e)) in zip(("LightGBM", "XGBoost", "CatBoost"), clf_ens)],
            temperature=win_temp if target == "win" else 1.0,
        )
        if target == "win":
            prob_cal = ens_clf.predict_race_win_probs(Xte, test["raceId"].values)
        else:
            prob_cal = ens_clf.predict_race_podium_probs(Xte, test["raceId"].values)
        race_probs[target] = prob_cal
        results[target]["Ensemble_Calibrated"] = {
            "roc_auc": round(float(roc_auc_score(test[target], prob_cal)), 4),
            "pr_auc": round(float(average_precision_score(test[target], prob_cal)), 4),
            "log_loss": round(float(log_loss(test[target], prob_cal)), 4),
            "brier": round(float(brier_score_loss(test[target], prob_cal)), 4),
        }

    results["race_level"] = evaluate_race_level(test, pos_blend, race_probs["podium"], race_probs["win"])
    results["win_softmax_temperature"] = round(win_temp, 4)
    return results


def _train_suite(df: pd.DataFrame, features: list[str], out_dir: Path, include_grid_model: bool = False) -> dict:
    """Fit production ensemble suite on `df` and save bundles to `out_dir`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    X = df[features]

    win_temp = _tune_win_temperature(df, features)
    pos_model = _fit_blend_regressor(X, df["finish_pct"], target_kind="finish_pct")
    pts_model = _fit_blend_regressor(X, df["points_modern"], target_kind="points_modern")
    pod_model = _fit_blend_classifier(X, df["podium"], temperature=1.0)
    win_model = _fit_blend_classifier(X, df["win"], temperature=win_temp)

    joblib.dump({"model": pos_model, "features": features}, out_dir / "finish_position.joblib")
    joblib.dump({"model": pts_model, "features": features}, out_dir / "points.joblib")
    joblib.dump({"model": pod_model, "features": features}, out_dir / "podium.joblib")
    joblib.dump({"model": win_model, "features": features}, out_dir / "win.joblib")

    if include_grid_model:
        grid_model = _fit_blend_regressor(X, df["grid_pct"], target_kind="grid_pct")
        joblib.dump({"model": grid_model, "features": features}, out_dir / "grid_position.joblib")

    return {"win_softmax_temperature": round(win_temp, 4)}


def train_and_evaluate(full_refit: bool = True, run_benchmark: bool = True) -> dict:
    """Full chronological benchmark + production model training pipeline."""
    feat_path = resolve_features_path()
    raw = pd.read_csv(feat_path)
    circuits = pd.read_csv(DATA_DIR / "circuits.csv")
    df = enrich_features(raw, circuits=circuits)

    race_df = df.dropna(subset=["positionOrder", "points"]).copy()
    train, test, cutoff_year = time_split(race_df, test_years=TEST_YEARS)

    metrics: dict = {
        "dataset": {
            "total_rows": int(len(race_df)),
            "year_min": int(race_df["year"].min()),
            "year_max": int(race_df["year"].max()),
            "train_years": f"{int(train['year'].min())}-{int(train['year'].max())}",
            "test_years": f"{int(test['year'].min())}-{int(test['year'].max())}",
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "test_races": int(test["raceId"].nunique()),
        }
    }

    if run_benchmark:
        print(f"=== Benchmarking Post-Qualifying Models (Train <{cutoff_year}, Test {cutoff_year}-{int(test['year'].max())}) ===")
        post_metrics = benchmark_models(train, test, POST_QUALI_FEATURES)
        metrics["post_qualifying"] = post_metrics
        print("Post-Qualifying Ensemble:", json.dumps({
            "finish_position": post_metrics["finish_position"]["Ensemble"],
            "points": post_metrics["points"]["Ensemble"],
            "podium": post_metrics["podium"]["Ensemble_Calibrated"],
            "win": post_metrics["win"]["Ensemble_Calibrated"],
            "race_level": post_metrics["race_level"],
        }, indent=2))

        print(f"\n=== Benchmarking Pre-Qualifying Models (No Grid/Quali, Test {cutoff_year}-{int(test['year'].max())}) ===")
        pre_metrics = benchmark_models(train, test, PRE_QUALI_FEATURES)
        # Also evaluate Pre-Quali predicted grid
        g_model = _fit_blend_regressor(train[PRE_QUALI_FEATURES], train["grid_pct"], target_kind="grid_pct")
        pred_grid = g_model.predict_finish_position(test[PRE_QUALI_FEATURES], test["field_size"].values)
        pre_metrics["grid_position"] = {
            "Ensemble": {
                "mae": round(float(mean_absolute_error(test["grid_clean"], pred_grid)), 4),
                "r2": round(float(r2_score(test["grid_clean"], pred_grid)), 4),
            }
        }
        metrics["pre_qualifying"] = pre_metrics
        print("Pre-Qualifying Ensemble:", json.dumps({
            "grid_position": pre_metrics["grid_position"]["Ensemble"],
            "finish_position": pre_metrics["finish_position"]["Ensemble"],
            "podium": pre_metrics["podium"]["Ensemble_Calibrated"],
            "win": pre_metrics["win"]["Ensemble_Calibrated"],
            "race_level": pre_metrics["race_level"],
        }, indent=2))

        # Qualifying Q3 model benchmark
        q_df = df.dropna(subset=["q1_sec", "q2_sec", "q3_sec"]).copy()
        qtr, qte, qcut = time_split(q_df, test_years=TEST_YEARS)
        q_delta_target = qtr["q3_sec"] - qtr["q2_sec"]
        q_reg_pool = _make_regressors(loss="mae")
        q_results = {}
        q_ens_deltas = []
        for name, est in q_reg_pool.items():
            est.fit(qtr[QUALI_Q3_FEATURES], q_delta_target)
            pred_q3 = qte["q2_sec"].values + est.predict(qte[QUALI_Q3_FEATURES])
            q_results[name] = {
                "mae": round(float(mean_absolute_error(qte["q3_sec"], pred_q3)), 4),
                "median_ae": round(float(np.median(np.abs(qte["q3_sec"].values - pred_q3))), 4),
                "r2": round(float(r2_score(qte["q3_sec"], pred_q3)), 4),
            }
            if name in ("LightGBM", "XGBoost", "CatBoost"):
                w = 1.2 if name == "CatBoost" else 1.0
                q_ens_deltas.append((w, pred_q3))
        q_blend = sum(w * p for w, p in q_ens_deltas) / sum(w for w, _ in q_ens_deltas)
        q_results["Ensemble"] = {
            "mae": round(float(mean_absolute_error(qte["q3_sec"], q_blend)), 4),
            "median_ae": round(float(np.median(np.abs(qte["q3_sec"].values - q_blend))), 4),
            "r2": round(float(r2_score(qte["q3_sec"], q_blend)), 4),
        }
        metrics["qualifying_q3"] = q_results
        print("\nQualifying Q3 Ensemble:", json.dumps(q_results["Ensemble"], indent=2))

        # Expanding-window per-season validation across last 3 seasons
        expanding = {}
        for eval_yr in sorted(test["year"].unique()):
            ey = int(eval_yr)
            tr_y = race_df[race_df["year"] < ey]
            te_y = race_df[race_df["year"] == ey]
            pm = _fit_blend_regressor(tr_y[POST_QUALI_FEATURES], tr_y["finish_pct"], target_kind="finish_pct")
            wm = _fit_blend_classifier(tr_y[POST_QUALI_FEATURES], tr_y["win"])
            podm = _fit_blend_classifier(tr_y[POST_QUALI_FEATURES], tr_y["podium"])
            p_pos = pm.predict_finish_position(te_y[POST_QUALI_FEATURES], te_y["field_size"].values)
            p_win = wm.predict_race_win_probs(te_y[POST_QUALI_FEATURES], te_y["raceId"].values)
            p_pod = podm.predict_race_podium_probs(te_y[POST_QUALI_FEATURES], te_y["raceId"].values)
            expanding[str(ey)] = {
                "finish_mae": round(float(mean_absolute_error(te_y["positionOrder"], p_pos)), 4),
                "win_auc": round(float(roc_auc_score(te_y["win"], p_win)), 4),
                "podium_auc": round(float(roc_auc_score(te_y["podium"], p_pod)), 4),
                **evaluate_race_level(te_y, p_pos, p_pod, p_win),
            }
        metrics["expanding_window_cv"] = expanding
        print("\nExpanding-Window Per-Season CV:", json.dumps(expanding, indent=2))

    # Fit & save production models
    fit_df = race_df if full_refit else train
    q_fit_df = df.dropna(subset=["q1_sec", "q2_sec", "q3_sec"]).copy()
    if not full_refit:
        q_fit_df = q_fit_df[q_fit_df["year"] < cutoff_year].copy()

    print(f"\nSaving production models trained on years {int(fit_df['year'].min())}-{int(fit_df['year'].max())} (n={len(fit_df):,})...")
    _train_suite(fit_df, POST_QUALI_FEATURES, MODELS_DIR, include_grid_model=False)
    _train_suite(fit_df, PRE_QUALI_FEATURES, PRE_QUALI_MODELS_DIR, include_grid_model=True)

    q_delta_model = _fit_blend_regressor(
        q_fit_df[QUALI_Q3_FEATURES], q_fit_df["q3_sec"] - q_fit_df["q2_sec"], target_kind="q3_delta", loss="mae"
    )
    joblib.dump({"model": DeltaQ3Regressor(q_delta_model), "features": QUALI_Q3_FEATURES}, MODELS_DIR / "quali_q3.joblib")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)

    meta = {
        "trained_through_year": int(fit_df["year"].max()),
        "trained_through_round": int(fit_df[fit_df["year"] == fit_df["year"].max()]["round"].max()),
        "post_quali_features": POST_QUALI_FEATURES,
        "pre_quali_features": PRE_QUALI_FEATURES,
        "quali_q3_features": QUALI_Q3_FEATURES,
    }
    with open(METADATA_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved models to {MODELS_DIR}/ and metrics to {METRICS_PATH}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Benchmark and train F1 prediction ensembles.")
    parser.add_argument("--no-full-refit", action="store_true", help="Keep models fit on train split only.")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip benchmark comparison and train production models only.")
    args = parser.parse_args()
    train_and_evaluate(full_refit=not args.no_full_refit, run_benchmark=not args.skip_benchmark)


if __name__ == "__main__":
    main()
