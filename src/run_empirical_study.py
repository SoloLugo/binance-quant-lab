"""
Validación Empírica con Datos Reales de Binance Vision (Plan Maestro §11–§12).

Reglas inquebrantables:
- NUNCA accede al Test Final Sellado (`assert len(partitioner.sealed_test_access_log) == 0`).
- Reproducibilidad estricta (`random_state=42`, `CostModel()` explícito).
- Registro trazable en `ExperimentTracker` (`data/experiments/EXP-XXXX.json`).
- Exporta todos los resultados reales observados a `data/experiments/empirical_study_results.json`.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from ablation import (
    ABLATION_ORDER,
    INTERPRETABILITY_CAUSALITY_WARNING,
    _selection_key,
    compute_feature_importance,
    compute_feature_stability,
    compute_permutation_importance,
    run_ablation_study,
)
from calibration_engine import (
    compare_calibrators,
    evaluate_calibration_by_regime,
)
from contracts import CostModel, LabelSpec
from data_loader import HistoricalDataLoader
from data_quality import DataQualityGate, timeframe_to_timedelta
from ev_engine import estimate_timeout_economics
from experiment_tracker import ExperimentTracker, _sanitize_for_json
from label_engine import LabelEngine
from pipeline import QuantFeaturePipeline
from probability_engine import MODEL_HIERARCHY, ProbabilityEngine
from splits import TemporalDatasetPartitioner
from validation import (
    analyze_by_regime,
    deflated_sharpe_ratio,
    run_walk_forward_validation,
)


RANDOM_STATE: int = 42
TP_MULT: float = 2.0
SL_MULT: float = 1.0
HORIZON_BARS: int = 24
SEALED_TEST_RATIO: float = 0.15
WF_N_SPLITS: int = 4
EV_MIN_THRESHOLD: float = 0.12
RISK_PER_TRADE_PCT: float = 0.01
INITIAL_BALANCE: float = 10000.0
CALIBRATION_METHOD_WF: str = "isotonic"

COST_SCENARIOS: Dict[str, CostModel] = {
    "low": CostModel(
        taker_fee_rate=0.0004,
        half_spread_bps=0.3,
        slippage_bps=0.5,
    ),
    "base": CostModel(),
    "stress": CostModel(
        taker_fee_rate=0.0006,
        half_spread_bps=1.0,
        slippage_bps=5.0,
    ),
}


def _aggregate_fold_backtest_metrics(fold_metrics: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calcula métricas económicas agregadas sobre los folds Walk-Forward."""
    if not fold_metrics:
        return {
            "compounded_net_return_pct": 0.0,
            "mean_fold_return_pct": 0.0,
            "max_fold_drawdown_pct": 0.0,
            "mean_fold_drawdown_pct": 0.0,
            "total_fees_usdt": 0.0,
            "total_funding_usdt": 0.0,
            "total_slippage_usdt": 0.0,
        }

    equity_mult = 1.0
    fold_returns: List[float] = []
    fold_dds: List[float] = []
    total_fees = 0.0
    total_funding = 0.0
    total_slippage = 0.0

    for fm in fold_metrics:
        bt = fm["backtest_metrics"]
        ret_pct = float(bt.get("total_return_pct", 0.0))
        dd_pct = float(bt.get("max_drawdown_pct", 0.0))
        equity_mult *= max(0.0, 1.0 + ret_pct / 100.0)
        fold_returns.append(ret_pct)
        fold_dds.append(dd_pct)
        total_fees += float(bt.get("total_fees_usdt", 0.0))
        total_funding += float(bt.get("total_funding_usdt", 0.0))
        total_slippage += float(bt.get("total_slippage_usdt", 0.0))

    return {
        "compounded_net_return_pct": float((equity_mult - 1.0) * 100.0),
        "mean_fold_return_pct": float(np.mean(fold_returns)),
        "max_fold_drawdown_pct": float(np.max(fold_dds)),
        "mean_fold_drawdown_pct": float(np.mean(fold_dds)),
        "total_fees_usdt": float(total_fees),
        "total_funding_usdt": float(total_funding),
        "total_slippage_usdt": float(total_slippage),
    }


def _summarize_timeout_returns(outcomes: pd.DataFrame) -> Dict[str, Any]:
    """Calcula estadísticas exactas del retorno bruto en R para los eventos TIMEOUT."""
    mask = outcomes["outcome_state"] == "TIMEOUT"
    timeout_r = pd.to_numeric(outcomes.loc[mask, "realized_r_gross"], errors="coerce").dropna()
    if timeout_r.empty:
        return {
            "count": 0,
            "mean_r": 0.0,
            "std_r": 0.0,
            "median_r": 0.0,
            "p10_r": 0.0,
            "p90_r": 0.0,
        }
    arr = timeout_r.to_numpy(dtype=float)
    return {
        "count": int(arr.size),
        "mean_r": float(np.mean(arr)),
        "std_r": float(np.std(arr, ddof=0)),
        "median_r": float(np.median(arr)),
        "p10_r": float(np.percentile(arr, 10)),
        "p90_r": float(np.percentile(arr, 90)),
    }


def _clean_supervised_split(
    features: pd.DataFrame,
    outcomes: pd.DataFrame,
    idx: pd.DatetimeIndex,
    feature_cols: Sequence[str],
) -> Tuple[pd.DataFrame, pd.Series]:
    """Extrae `(X, y)` sin NaNs sobre el índice temporal `idx`."""
    X_raw = features.reindex(idx)[list(feature_cols)]
    y_raw = outcomes.reindex(idx)["target_tp_before_sl"]
    mask = X_raw.notna().all(axis=1) & y_raw.notna()
    return X_raw.loc[mask], y_raw.loc[mask].astype(int)


def _run_dev_split_model_and_calibration_study(
    direction: str,
    features: pd.DataFrame,
    outcomes: pd.DataFrame,
    partitioner: TemporalDatasetPartitioner,
    full_feature_cols: List[str],
) -> Dict[str, Any]:
    """
    Evalúa los 5 modelos de `ProbabilityEngine` y la comparativa de calibradores
    (`none`, `platt`, `isotonic`) exclusivamente sobre `dev_split` (`train`, `calib`, `val`).
    """
    df_tr_part, df_ca_part, df_va_part = partitioner.get_dev_split()

    X_tr, y_tr = _clean_supervised_split(features, outcomes, df_tr_part.index, full_feature_cols)
    X_ca, y_ca = _clean_supervised_split(features, outcomes, df_ca_part.index, full_feature_cols)
    X_va, y_va = _clean_supervised_split(features, outcomes, df_va_part.index, full_feature_cols)

    prob_engine = ProbabilityEngine(direction=direction, random_state=RANDOM_STATE)
    pe_res = prob_engine.train_and_compare(
        df_train=X_tr,
        y_train=y_tr,
        df_val=X_va,
        y_val=y_va,
        feature_cols=full_feature_cols,
        model_names=list(MODEL_HIERARCHY),
    )

    best_model_name = pe_res["best_model_name"]
    models_to_calibrate = [best_model_name]
    if "lightgbm" not in models_to_calibrate:
        models_to_calibrate.append("lightgbm")

    regime_bull_val = features.reindex(X_va.index)["ctx_btc_bull_regime"]
    regime_vol_val = features.reindex(X_va.index)["ctx_vol_regime_state"]

    calibration_studies: Dict[str, Any] = {}
    for m_name in models_to_calibrate:
        raw_calib_probs = prob_engine.predict_proba(X_ca, model_name=m_name)
        raw_val_probs = prob_engine.predict_proba(X_va, model_name=m_name)

        cal_comp = compare_calibrators(
            raw_calib_probs=raw_calib_probs,
            y_calib=y_ca.to_numpy(dtype=int),
            raw_val_probs=raw_val_probs,
            y_val=y_va.to_numpy(dtype=int),
            methods=("none", "platt", "isotonic"),
            n_bins=10,
            random_state=RANDOM_STATE,
        )

        best_cal_method = cal_comp["best_method"]
        cal_by_regime_per_method: Dict[str, Any] = {}
        for method_name in ("none", "platt", "isotonic"):
            p_cal_val = cal_comp["val_predictions"][method_name]
            cal_by_regime_per_method[method_name] = {
                "ctx_btc_bull_regime": evaluate_calibration_by_regime(
                    y_true=y_va.to_numpy(dtype=int),
                    p_pred=p_cal_val,
                    regime_series=regime_bull_val,
                    n_bins=5,
                ),
                "ctx_vol_regime_state": evaluate_calibration_by_regime(
                    y_true=y_va.to_numpy(dtype=int),
                    p_pred=p_cal_val,
                    regime_series=regime_vol_val,
                    n_bins=5,
                ),
            }

        calibration_studies[m_name] = {
            "best_method": best_cal_method,
            "val_metrics": cal_comp["val_metrics"],
            "calibration_by_regime": cal_by_regime_per_method,
        }

    return {
        "direction": direction,
        "n_features": len(full_feature_cols),
        "split_clean_sizes": {
            "train": int(len(X_tr)),
            "calib": int(len(X_ca)),
            "val": int(len(X_va)),
        },
        "best_model_name": best_model_name,
        "model_comparison_val": pe_res["val_metrics"],
        "calibration_studies": calibration_studies,
    }


def _compute_interpretability_for_wf(
    wf_res: Dict[str, Any],
    feature_cols: List[str],
    features: pd.DataFrame,
    outcomes: pd.DataFrame,
    partitioner: TemporalDatasetPartitioner,
    direction: str,
    model_name: str = "lightgbm",
) -> Dict[str, Any]:
    """
    Calcula importancia nativa por fold y agregada, importancia por permutación
    sobre `val` (`n_repeats=5`, `scoring='neg_brier_score'`) y estabilidad entre folds.
    """
    if not feature_cols or model_name == "base_rate":
        return {
            "applicable": False,
            "reason": "El modelo seleccionado no utiliza features (base_rate).",
            "causality_warning": INTERPRETABILITY_CAUSALITY_WARNING,
        }

    fold_native_dfs: List[pd.DataFrame] = []
    fold_perm_dfs: List[pd.DataFrame] = []

    for art in wf_res["fold_artifacts"]:
        model = art["model"]
        cols = art["feature_cols"]
        X_val_fold = art["X_val"]
        y_val_fold = art["y_val"]

        df_nat = compute_feature_importance(model=model, feature_cols=cols)
        fold_native_dfs.append(df_nat)

        df_perm = compute_permutation_importance(
            model=model,
            X_val=X_val_fold,
            y_val=y_val_fold,
            feature_cols=cols,
            n_repeats=5,
            random_state=RANDOM_STATE,
        )
        fold_perm_dfs.append(df_perm)

    # Agregado de importancia nativa promedio entre folds
    nat_merged = pd.concat(
        [df.set_index("feature")["importance_norm"] for df in fold_native_dfs],
        axis=1,
    )
    nat_mean = nat_merged.mean(axis=1)
    nat_std = nat_merged.std(axis=1, ddof=0)
    nat_summary = (
        pd.DataFrame(
            {
                "feature": nat_mean.index,
                "importance_norm_mean": nat_mean.to_numpy(dtype=float),
                "importance_norm_std": nat_std.to_numpy(dtype=float),
            }
        )
        .sort_values(by=["importance_norm_mean", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    nat_summary["rank"] = np.arange(1, len(nat_summary) + 1, dtype=int)

    # Agregado de importancia por permutación promedio entre folds
    perm_merged = pd.concat(
        [df.set_index("feature")["importance_mean"] for df in fold_perm_dfs],
        axis=1,
    )
    perm_mean = perm_merged.mean(axis=1)
    perm_std_folds = perm_merged.std(axis=1, ddof=0)
    perm_summary = (
        pd.DataFrame(
            {
                "feature": perm_mean.index,
                "importance_mean_across_folds": perm_mean.to_numpy(dtype=float),
                "importance_std_across_folds": perm_std_folds.to_numpy(dtype=float),
            }
        )
        .sort_values(by=["importance_mean_across_folds", "feature"], ascending=[False, True])
        .reset_index(drop=True)
    )
    perm_summary["rank"] = np.arange(1, len(perm_summary) + 1, dtype=int)

    # También calculamos permutación sobre el dev_split `val` entrenado en dev_split `train`
    df_tr_part, _, df_va_part = partitioner.get_dev_split()
    X_tr_dev, y_tr_dev = _clean_supervised_split(features, outcomes, df_tr_part.index, feature_cols)
    X_va_dev, y_va_dev = _clean_supervised_split(features, outcomes, df_va_part.index, feature_cols)
    pe_dev = ProbabilityEngine(direction=direction, random_state=RANDOM_STATE)
    pe_dev_res = pe_dev.train_and_compare(
        df_train=X_tr_dev,
        y_train=y_tr_dev,
        df_val=X_va_dev,
        y_val=y_va_dev,
        feature_cols=feature_cols,
        model_names=[model_name],
    )
    dev_model = pe_dev_res["models"][model_name]
    dev_native_df = compute_feature_importance(dev_model, feature_cols)
    dev_perm_df = compute_permutation_importance(
        model=dev_model,
        X_val=X_va_dev,
        y_val=y_va_dev,
        feature_cols=feature_cols,
        n_repeats=5,
        random_state=RANDOM_STATE,
    )

    stability_native_top5 = compute_feature_stability(fold_native_dfs, top_k=5)
    stability_native_top15 = compute_feature_stability(fold_native_dfs, top_k=15)
    stability_perm_top5 = compute_feature_stability(fold_perm_dfs, top_k=5)
    stability_perm_top15 = compute_feature_stability(fold_perm_dfs, top_k=15)

    return {
        "applicable": True,
        "causality_warning": INTERPRETABILITY_CAUSALITY_WARNING,
        "wf_native_top15": nat_summary.head(15).to_dict(orient="records"),
        "wf_permutation_top15": perm_summary.head(15).to_dict(orient="records"),
        "dev_val_native_top15": dev_native_df.head(15).to_dict(orient="records"),
        "dev_val_permutation_top15": dev_perm_df.head(15).to_dict(orient="records"),
        "stability_native_top5": stability_native_top5,
        "stability_native_top15": stability_native_top15,
        "stability_permutation_top5": stability_perm_top5,
        "stability_permutation_top15": stability_perm_top15,
    }


def _strip_wf_for_json(wf_res: Dict[str, Any]) -> Dict[str, Any]:
    """Serializa el resultado de `run_walk_forward_validation` sin objetos sklearn ni DataFrames crudos."""
    agg_bt = _aggregate_fold_backtest_metrics(wf_res["fold_metrics"])
    summary = dict(wf_res["summary"])
    summary.update(agg_bt)
    return {
        "direction": wf_res["direction"],
        "model_name": wf_res["model_name"],
        "calibration_method": wf_res["calibration_method"],
        "n_features": len(wf_res["feature_cols"]),
        "feature_cols": list(wf_res["feature_cols"]),
        "n_splits": wf_res["n_splits"],
        "random_state": wf_res["random_state"],
        "summary": summary,
        "fold_metrics": wf_res["fold_metrics"],
    }


def run_empirical_study() -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=" * 80)
    print("BINANCE QUANT LAB — VALIDACIÓN EMPÍRICA CON DATOS REALES (BINANCE VISION)")
    print("=" * 80)

    # ------------------------------------------------------------------
    # 1. Carga, Validación de Calidad y Manifiestos Reproducibles
    # ------------------------------------------------------------------
    print("\n[1/7] Cargando y validando BTCUSDT 15m, ETHUSDT 15m y BTCUSDT Funding Rate...")
    loader = HistoricalDataLoader(raw_dir="data/raw", manifests_dir="data/manifests")
    df_btc, manifest_btc = loader.load_and_validate_klines(
        symbol="BTCUSDT",
        interval="15m",
        dataset_version="BTCUSDT_15m_dataset_v1.0",
        save_manifest=True,
    )
    df_eth, manifest_eth = loader.load_and_validate_klines(
        symbol="ETHUSDT",
        interval="15m",
        dataset_version="ETHUSDT_15m_dataset_v1.0",
        save_manifest=True,
    )
    df_funding = loader.load_funding_rate(symbol="BTCUSDT")

    gate = DataQualityGate()
    quality_btc = gate.validate_klines(df_btc, symbol="BTCUSDT", timeframe="15m")
    quality_eth = gate.validate_klines(df_eth, symbol="ETHUSDT", timeframe="15m")
    alignment = gate.validate_alignment(df_btc, df_eth, df_funding)

    print(
        f"  BTCUSDT: {len(df_btc):,} velas | {df_btc.index[0]} -> {df_btc.index[-1]} | "
        f"missing_bars={quality_btc.missing_bars_count} | hash={manifest_btc.dataset_hash[:16]}..."
    )
    print(
        f"  ETHUSDT: {len(df_eth):,} velas | {df_eth.index[0]} -> {df_eth.index[-1]} | "
        f"missing_bars={quality_eth.missing_bars_count} | hash={manifest_eth.dataset_hash[:16]}..."
    )
    print(
        f"  Funding: {len(df_funding):,} registros | alignment_passed={alignment['passed']} | "
        f"overlap_ratio={alignment['overlap_ratio']:.6f}"
    )

    # ------------------------------------------------------------------
    # 2. Features Causales y Etiquetas Triple-Barrier (LONG & SHORT)
    # ------------------------------------------------------------------
    print("\n[2/7] Construyendo features causales (incl. Market Structure) y etiquetas Triple-Barrier...")
    pipe = QuantFeaturePipeline(
        tp_mult=TP_MULT,
        sl_mult=SL_MULT,
        horizon_bars=HORIZON_BARS,
        include_market_structure=True,
    )
    features = pipe.build_features(df_btc=df_btc, df_eth=df_eth, df_funding=df_funding)

    label_spec = LabelSpec(
        tp_mult=TP_MULT,
        sl_mult=SL_MULT,
        horizon_bars=HORIZON_BARS,
        entry_mode="next_open",
        exclude_ambiguous=True,
    )
    label_engine = LabelEngine(spec=label_spec)
    outcomes_long = label_engine.compute_outcomes(df_btc, features["atr_pct"], direction="LONG")
    outcomes_short = label_engine.compute_outcomes(df_btc, features["atr_pct"], direction="SHORT")

    label_summary_long = LabelEngine.summarize_outcomes(outcomes_long)
    label_summary_long["timeout_returns_gross"] = _summarize_timeout_returns(outcomes_long)
    label_summary_long["timeout_economics_full_sample_ref"] = estimate_timeout_economics(
        outcomes_long
    ).to_dict()

    label_summary_short = LabelEngine.summarize_outcomes(outcomes_short)
    label_summary_short["timeout_returns_gross"] = _summarize_timeout_returns(outcomes_short)
    label_summary_short["timeout_economics_full_sample_ref"] = estimate_timeout_economics(
        outcomes_short
    ).to_dict()

    ta_cols = [c for c in features.columns if c.startswith("ta_")]
    sm_cols = [c for c in features.columns if c.startswith("sm_")]
    deriv_cols = [c for c in features.columns if c.startswith("deriv_")]
    ctx_cols = [c for c in features.columns if c.startswith("ctx_")]
    ms_cols = [c for c in features.columns if c.startswith("ms_")]
    full_m5_cols = ta_cols + sm_cols + deriv_cols + ctx_cols + ms_cols

    print(
        f"  Features construidas: total={len(features.columns)} "
        f"(ta={len(ta_cols)}, sm={len(sm_cols)}, deriv={len(deriv_cols)}, "
        f"ctx={len(ctx_cols)}, ms={len(ms_cols)}, M5={len(full_m5_cols)})"
    )
    print(
        f"  Labels LONG : WIN={label_summary_long['percentages']['WIN']:.2f}%, "
        f"LOSS={label_summary_long['percentages']['LOSS']:.2f}%, "
        f"TIMEOUT={label_summary_long['percentages']['TIMEOUT']:.2f}%, "
        f"AMBIGUOUS={label_summary_long['percentages']['AMBIGUOUS']:.2f}%"
    )
    print(
        f"  Labels SHORT: WIN={label_summary_short['percentages']['WIN']:.2f}%, "
        f"LOSS={label_summary_short['percentages']['LOSS']:.2f}%, "
        f"TIMEOUT={label_summary_short['percentages']['TIMEOUT']:.2f}%, "
        f"AMBIGUOUS={label_summary_short['percentages']['AMBIGUOUS']:.2f}%"
    )

    # ------------------------------------------------------------------
    # 3. Particionamiento Temporal con Purging, Embargo y Sealed Test
    # ------------------------------------------------------------------
    print("\n[3/7] Particionando temporalmente (purge=24, embargo=24, sealed_test=15%)...")
    bar_delta = timeframe_to_timedelta("15m")
    partitioner_long = TemporalDatasetPartitioner(
        df=df_btc,
        purge_bars=HORIZON_BARS,
        embargo_bars=HORIZON_BARS,
        horizon_bars=HORIZON_BARS,
        sealed_test_ratio=SEALED_TEST_RATIO,
        bar_delta=bar_delta,
    )
    partitioner_short = TemporalDatasetPartitioner(
        df=df_btc,
        purge_bars=HORIZON_BARS,
        embargo_bars=HORIZON_BARS,
        horizon_bars=HORIZON_BARS,
        sealed_test_ratio=SEALED_TEST_RATIO,
        bar_delta=bar_delta,
    )

    split_spec_long = partitioner_long.describe_split()
    split_spec_short = partitioner_short.describe_split()
    print(
        f"  Dev size={partitioner_long.dev_size:,} | "
        f"Sealed Test size={partitioner_long.sealed_test_size:,} "
        f"({split_spec_long.sealed_test_start} -> {split_spec_long.sealed_test_end}) [INTACTO]"
    )

    # ------------------------------------------------------------------
    # 4. Comparativa de 5 Modelos + Calibradores sobre dev_split (LONG y SHORT)
    # ------------------------------------------------------------------
    print("\n[4/7] Evaluando 5 modelos (ProbabilityEngine) y 3 calibradores sobre dev_split...")
    dev_study_long = _run_dev_split_model_and_calibration_study(
        direction="LONG",
        features=features,
        outcomes=outcomes_long,
        partitioner=partitioner_long,
        full_feature_cols=full_m5_cols,
    )
    dev_study_short = _run_dev_split_model_and_calibration_study(
        direction="SHORT",
        features=features,
        outcomes=outcomes_short,
        partitioner=partitioner_short,
        full_feature_cols=full_m5_cols,
    )
    print(
        f"  LONG  best dev model={dev_study_long['best_model_name']} "
        f"(Brier={dev_study_long['model_comparison_val'][dev_study_long['best_model_name']]['brier_score']:.5f})"
    )
    print(
        f"  SHORT best dev model={dev_study_short['best_model_name']} "
        f"(Brier={dev_study_short['model_comparison_val'][dev_study_short['best_model_name']]['brier_score']:.5f})"
    )

    # ------------------------------------------------------------------
    # 5. Walk-Forward Ablation Study M0–M4 + M5_Full+MarketStructure (LONG y SHORT)
    # ------------------------------------------------------------------
    print(f"\n[5/7] Ejecutando Ablation Study M0–M5 en Walk-Forward ({WF_N_SPLITS} folds, LONG y SHORT)...")
    base_cost_model = CostModel()
    tracker = ExperimentTracker(experiments_dir="data/experiments")

    direction_configs = [
        ("LONG", outcomes_long, partitioner_long),
        ("SHORT", outcomes_short, partitioner_short),
    ]

    wf_ablation_output: Dict[str, Any] = {}
    all_experiment_ids: List[str] = []

    for direction, outcomes_dir, part_dir in direction_configs:
        print(f"  -> Ejecutando M0–M4 ({direction})...")
        ab_res = run_ablation_study(
            df_ohlcv=df_btc,
            features=features,
            outcomes=outcomes_dir,
            partitioner=part_dir,
            direction=direction,
            model_name="lightgbm",
            calibration_method=CALIBRATION_METHOD_WF,
            cost_model=base_cost_model,
            ev_min_threshold=EV_MIN_THRESHOLD,
            n_splits=WF_N_SPLITS,
            random_state=RANDOM_STATE,
            tracker=tracker,
            dataset_version=manifest_btc.dataset_version,
            feature_version="v2.0_with_ms",
            label_version=label_spec.label_version,
            tp_mult=TP_MULT,
            sl_mult=SL_MULT,
            horizon_bars=HORIZON_BARS,
            risk_per_trade_pct=RISK_PER_TRADE_PCT,
            initial_balance=INITIAL_BALANCE,
            df_funding=df_funding,
        )

        print(f"  -> Ejecutando M5_Full+MarketStructure ({direction}, {len(full_m5_cols)} features)...")
        m5_wf = run_walk_forward_validation(
            df_ohlcv=df_btc,
            features=features,
            outcomes=outcomes_dir,
            partitioner=part_dir,
            feature_cols=full_m5_cols,
            direction=direction,
            model_name="lightgbm",
            calibration_method=CALIBRATION_METHOD_WF,
            cost_model=base_cost_model,
            ev_min_threshold=EV_MIN_THRESHOLD,
            n_splits=WF_N_SPLITS,
            random_state=RANDOM_STATE,
            tp_mult=TP_MULT,
            sl_mult=SL_MULT,
            horizon_bars=HORIZON_BARS,
            risk_per_trade_pct=RISK_PER_TRADE_PCT,
            initial_balance=INITIAL_BALANCE,
            df_funding=df_funding,
        )

        # Recalculamos DSR con n_trials=6 (M0..M5) para comparación justa entre los 6 candidatos
        all_candidates_raw: Dict[str, Dict[str, Any]] = {}
        for cname in ABLATION_ORDER:
            all_candidates_raw[cname] = ab_res["results"][cname]
        all_candidates_raw["M5_Full+MarketStructure"] = m5_wf

        candidate_order = list(ABLATION_ORDER) + ["M5_Full+MarketStructure"]
        for cname in candidate_order:
            oos_t = all_candidates_raw[cname]["oos_trades"]
            r_arr = (
                oos_t["realized_r_net"].to_numpy(dtype=float)
                if not oos_t.empty
                else np.array([], dtype=float)
            )
            all_candidates_raw[cname]["summary"]["dsr_6_trials"] = deflated_sharpe_ratio(
                returns=r_arr,
                n_trials=len(candidate_order),
            )

        # Registrar M5 en ExperimentTracker
        m5_fm = m5_wf["fold_metrics"]
        m5_train_period = f"{m5_fm[0]['train_start']} -> {m5_fm[-1]['train_end']}"
        m5_val_period = f"{m5_fm[0]['val_start']} -> {m5_fm[-1]['val_end']}"
        m5_summ = dict(m5_wf["summary"])
        m5_summ.update(_aggregate_fold_backtest_metrics(m5_fm))
        m5_rec = tracker.log_experiment(
            hypothesis=f"Ablation {direction} - M5_Full+MarketStructure (['ta', 'sm', 'deriv', 'ctx', 'ms'])",
            dataset_version=manifest_btc.dataset_version,
            feature_version="v2.0_with_ms",
            label_version=label_spec.label_version,
            model_name="M5_Full+MarketStructure:lightgbm",
            parameters={
                "direction": direction,
                "ablation_config": "M5_Full+MarketStructure",
                "base_model": "lightgbm",
                "calibration_method": CALIBRATION_METHOD_WF,
                "ev_min_threshold": EV_MIN_THRESHOLD,
                "n_splits": WF_N_SPLITS,
                "n_features": len(full_m5_cols),
                "feature_cols": full_m5_cols,
                "tp_mult": TP_MULT,
                "sl_mult": SL_MULT,
                "horizon_bars": HORIZON_BARS,
            },
            train_period=m5_train_period,
            val_period=m5_val_period,
            test_period="SEALED_NOT_TOUCHED",
            cost_assumptions=base_cost_model.to_dict(),
            metrics=m5_summ,
            random_seed=RANDOM_STATE,
            result="COMPLETED",
            conclusion=(
                f"WF Validation ({WF_N_SPLITS} folds): Brier={m5_summ['mean_brier']:.4f}, "
                f"LogLoss={m5_summ['mean_log_loss']:.4f}, AUC={m5_summ['mean_auc']:.4f}, "
                f"Trades={m5_summ['total_trades']}, E[R]={m5_summ['mean_expectancy_r']:.4f}."
            ),
        )

        exp_id_map: Dict[str, str] = {}
        for cname, eid in zip(ABLATION_ORDER, ab_res["experiment_ids"]):
            exp_id_map[cname] = eid
        exp_id_map["M5_Full+MarketStructure"] = m5_rec.experiment_id
        all_experiment_ids.extend(list(exp_id_map.values()))

        # Mejor candidato global (M0–M5) y mejor candidato ML con features (M1–M5)
        best_overall_name = min(
            candidate_order,
            key=lambda c: _selection_key(all_candidates_raw[c]["summary"]),
        )
        ml_candidates = [c for c in candidate_order if c != "M0_Baseline"]
        best_ml_name = min(
            ml_candidates,
            key=lambda c: _selection_key(all_candidates_raw[c]["summary"]),
        )

        # Tabla comparativa completa M0–M5
        comparison_rows: List[Dict[str, Any]] = []
        candidates_serialized: Dict[str, Any] = {}
        for cname in candidate_order:
            wf_c = all_candidates_raw[cname]
            ser = _strip_wf_for_json(wf_c)
            ser["experiment_id"] = exp_id_map[cname]
            candidates_serialized[cname] = ser
            s = ser["summary"]
            comparison_rows.append(
                {
                    "config": cname,
                    "experiment_id": exp_id_map[cname],
                    "model_name": ser["model_name"],
                    "n_features": ser["n_features"],
                    "mean_brier": s["mean_brier"],
                    "std_brier": s["std_brier"],
                    "mean_log_loss": s["mean_log_loss"],
                    "mean_auc": s["mean_auc"],
                    "mean_ece": s["mean_ece"],
                    "total_trades": s["total_trades"],
                    "mean_expectancy_r": s["mean_expectancy_r"],
                    "compounded_net_return_pct": s["compounded_net_return_pct"],
                    "max_fold_drawdown_pct": s["max_fold_drawdown_pct"],
                    "positive_ev_fold_ratio": s["positive_ev_fold_ratio"],
                    "dsr_probability_1_trial": s["dsr"]["dsr_probability"],
                    "dsr_probability_6_trials": s["dsr_6_trials"]["dsr_probability"],
                }
            )

        print(
            f"  -> {direction}: best_overall={best_overall_name}, best_ml={best_ml_name} "
            f"(Brier={all_candidates_raw[best_ml_name]['summary']['mean_brier']:.5f}, "
            f"AUC={all_candidates_raw[best_ml_name]['summary']['mean_auc']:.4f}, "
            f"Trades={all_candidates_raw[best_ml_name]['summary']['total_trades']})"
        )

        # ------------------------------------------------------------------
        # 6. Regime Analysis, Cost Sensitivity & Interpretability
        # ------------------------------------------------------------------
        print(f"  -> Ejecutando Regime Analysis, Cost Sensitivity e Interpretabilidad ({direction})...")

        # Evaluamos sobre best_overall; si es M0_Baseline (sin features/trades), también sobre best_ml
        targets_for_deep_eval = [best_overall_name]
        if best_ml_name not in targets_for_deep_eval:
            targets_for_deep_eval.append(best_ml_name)

        deep_analysis: Dict[str, Any] = {}
        for target_name in targets_for_deep_eval:
            wf_target = all_candidates_raw[target_name]
            target_cols = list(wf_target["feature_cols"])
            target_model_name = wf_target["model_name"]
            oos_trades = wf_target["oos_trades"]

            # Regime analysis
            regime_breakdown = {
                "ctx_market_regime": analyze_by_regime(oos_trades, features["ctx_market_regime"]),
                "ctx_vol_regime_state": analyze_by_regime(oos_trades, features["ctx_vol_regime_state"]),
                "ctx_deriv_funding_regime": analyze_by_regime(
                    oos_trades, features["ctx_deriv_funding_regime"]
                ),
            }

            # Cost sensitivity (Low / Base / Stress)
            cost_sensitivity: Dict[str, Any] = {}
            for scen_name, scen_cost in COST_SCENARIOS.items():
                if scen_name == "base":
                    scen_wf = wf_target
                else:
                    scen_wf = run_walk_forward_validation(
                        df_ohlcv=df_btc,
                        features=features,
                        outcomes=outcomes_dir,
                        partitioner=part_dir,
                        feature_cols=target_cols,
                        direction=direction,
                        model_name=target_model_name,
                        calibration_method=CALIBRATION_METHOD_WF,
                        cost_model=scen_cost,
                        ev_min_threshold=EV_MIN_THRESHOLD,
                        n_splits=WF_N_SPLITS,
                        random_state=RANDOM_STATE,
                        tp_mult=TP_MULT,
                        sl_mult=SL_MULT,
                        horizon_bars=HORIZON_BARS,
                        risk_per_trade_pct=RISK_PER_TRADE_PCT,
                        initial_balance=INITIAL_BALANCE,
                        df_funding=df_funding,
                    )
                scen_agg = _aggregate_fold_backtest_metrics(scen_wf["fold_metrics"])
                scen_summ = dict(scen_wf["summary"])
                scen_summ.update(scen_agg)
                cost_sensitivity[scen_name] = {
                    "cost_model": scen_cost.to_dict(),
                    "total_trades": scen_summ["total_trades"],
                    "mean_expectancy_r": scen_summ["mean_expectancy_r"],
                    "compounded_net_return_pct": scen_summ["compounded_net_return_pct"],
                    "max_fold_drawdown_pct": scen_summ["max_fold_drawdown_pct"],
                    "positive_ev_fold_ratio": scen_summ["positive_ev_fold_ratio"],
                    "total_fees_usdt": scen_summ["total_fees_usdt"],
                    "total_funding_usdt": scen_summ["total_funding_usdt"],
                    "total_slippage_usdt": scen_summ["total_slippage_usdt"],
                    "bootstrap_ci": scen_summ["bootstrap_ci"],
                    "monte_carlo_dd": scen_summ["monte_carlo_dd"],
                    "dsr": scen_summ["dsr"],
                }

            # Interpretability
            interpretability = _compute_interpretability_for_wf(
                wf_res=wf_target,
                feature_cols=target_cols,
                features=features,
                outcomes=outcomes_dir,
                partitioner=part_dir,
                direction=direction,
                model_name=target_model_name,
            )

            deep_analysis[target_name] = {
                "regime_analysis": regime_breakdown,
                "cost_sensitivity": cost_sensitivity,
                "interpretability": interpretability,
            }

        wf_ablation_output[direction] = {
            "best_overall_candidate": best_overall_name,
            "best_ml_candidate": best_ml_name,
            "experiment_ids": exp_id_map,
            "comparison_table": comparison_rows,
            "candidates": candidates_serialized,
            "deep_analysis": deep_analysis,
        }

    # ------------------------------------------------------------------
    # 7. Verificación de Integridad del Test Final Sellado y Persistencia
    # ------------------------------------------------------------------
    print("\n[7/7] Verificando integridad del Test Final Sellado y guardando resultados...")
    assert len(partitioner_long.sealed_test_access_log) == 0, (
        "VIOLACIÓN CRÍTICA: partitioner_long accedió al Test Final Sellado."
    )
    assert len(partitioner_short.sealed_test_access_log) == 0, (
        "VIOLACIÓN CRÍTICA: partitioner_short accedió al Test Final Sellado."
    )

    elapsed_sec = time.perf_counter() - t0
    results_payload: Dict[str, Any] = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": float(elapsed_sec),
            "random_state": RANDOM_STATE,
            "tp_mult": TP_MULT,
            "sl_mult": SL_MULT,
            "horizon_bars": HORIZON_BARS,
            "sealed_test_ratio": SEALED_TEST_RATIO,
            "wf_n_splits": WF_N_SPLITS,
            "ev_min_threshold": EV_MIN_THRESHOLD,
            "calibration_method_wf": CALIBRATION_METHOD_WF,
            "base_cost_model": base_cost_model.to_dict(),
            "sealed_test_touched": False,
            "sealed_test_access_log_long": partitioner_long.sealed_test_access_log,
            "sealed_test_access_log_short": partitioner_short.sealed_test_access_log,
            "causality_warning": INTERPRETABILITY_CAUSALITY_WARNING,
        },
        "data_quality": {
            "btc_manifest": manifest_btc.to_dict(),
            "eth_manifest": manifest_eth.to_dict(),
            "btc_quality_report": quality_btc.to_dict(),
            "eth_quality_report": quality_eth.to_dict(),
            "funding_summary": {
                "row_count": int(len(df_funding)),
                "start_timestamp": df_funding.index[0].isoformat() if not df_funding.empty else None,
                "end_timestamp": df_funding.index[-1].isoformat() if not df_funding.empty else None,
                "mean_funding_rate": float(df_funding["funding_rate"].mean()) if not df_funding.empty else None,
                "std_funding_rate": float(df_funding["funding_rate"].std()) if not df_funding.empty else None,
                "min_funding_rate": float(df_funding["funding_rate"].min()) if not df_funding.empty else None,
                "max_funding_rate": float(df_funding["funding_rate"].max()) if not df_funding.empty else None,
            },
            "alignment_report": alignment,
        },
        "feature_inventory": {
            "total_columns": int(len(features.columns)),
            "ta_count": len(ta_cols),
            "sm_count": len(sm_cols),
            "deriv_count": len(deriv_cols),
            "ctx_count": len(ctx_cols),
            "ms_count": len(ms_cols),
            "m5_total_count": len(full_m5_cols),
            "ta_cols": ta_cols,
            "sm_cols": sm_cols,
            "deriv_cols": deriv_cols,
            "ctx_cols": ctx_cols,
            "ms_cols": ms_cols,
        },
        "labels": {
            "spec": label_spec.to_dict(),
            "LONG": label_summary_long,
            "SHORT": label_summary_short,
        },
        "splits": {
            "LONG": {
                "split_spec": split_spec_long.to_dict(),
                "dev_size": int(partitioner_long.dev_size),
                "sealed_test_size": int(partitioner_long.sealed_test_size),
            },
            "SHORT": {
                "split_spec": split_spec_short.to_dict(),
                "dev_size": int(partitioner_short.dev_size),
                "sealed_test_size": int(partitioner_short.sealed_test_size),
            },
        },
        "dev_split_study": {
            "LONG": dev_study_long,
            "SHORT": dev_study_short,
        },
        "walk_forward_ablation": wf_ablation_output,
        "experiment_ids": all_experiment_ids,
    }

    out_path = Path("data/experiments/empirical_study_results.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sanitized = _sanitize_for_json(results_payload)
    with out_path.open("w", encoding="utf-8") as fh:
        json.dump(sanitized, fh, indent=2, ensure_ascii=False, allow_nan=False)

    print(f"\nEstudio empírico completado en {elapsed_sec:.1f}s.")
    print(f"Resultados guardados en: {out_path}")
    print(f"Experimentos registrados: {all_experiment_ids}")
    print("Verificación Test Final Sellado: 0 accesos (INTACTO).")
    return sanitized


if __name__ == "__main__":
    run_empirical_study()
