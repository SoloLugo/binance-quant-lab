# ABLATION REPORT — Binance Quant Lab (Estudio M0–M5 en Walk-Forward)

**Fecha de generación (UTC):** `2026-11-30T16:25:18+00:00`  
**Script reproducible:** `src/run_empirical_study.py`  
**Artefacto de resultados exactos:** `data/experiments/empirical_study_results.json`  
**Experimentos registrados:** `EXP-0001` a `EXP-0012` (`data/experiments/registry.jsonl`)  
**Protocolo:** 4 folds Walk-Forward expansivos purgados (`purge=24`, `embargo=24`), exclusivamente sobre el bloque de desarrollo (`84,408` velas). **Test Final Sellado (`14,904` velas): INTACTO (`SEALED_NOT_TOUCHED`, 0 accesos).**

> **ADVERTENCIA (Plan Maestro §12):** La importancia de features (nativa o por permutación) mide únicamente asociación/contribución predictiva dentro del modelo evaluado y **NO debe interpretarse como causalidad económica ni estructural**.

---

## 1. Inventario de Familias de Features Evaluadas

| Configuración | Modelo Base | Familias Incluidas | Nº Features |
|---|---|---|---:|
| `M0_Baseline` | `base_rate` | Frecuencia empírica histórica (sin features) | 0 |
| `M1_Technical` | `lightgbm` | `ta_*` | 14 |
| `M2_TA+Microstructure` | `lightgbm` | `ta_* + sm_*` | 21 |
| `M3_TA+Micro+Derivatives` | `lightgbm` | `ta_* + sm_* + deriv_*` | 24 |
| `M4_Full_Context` | `lightgbm` | `ta_* + sm_* + deriv_* + ctx_*` | 34 |
| `M5_Full+MarketStructure` | `lightgbm` | `ta_* + sm_* + deriv_* + ctx_* + ms_*` | 52 |

*Nota:* Todas las configuraciones se evaluaron sobre exactamente los mismos 4 folds Walk-Forward, con `calibration_method="isotonic"`, `CostModel()` base (`taker=5bps`, `half_spread=0.5bps`, `slippage=1.5bps`), `ev_min_threshold=0.12`, `random_state=42`. El Deflated Sharpe Ratio (`DSR`) se reporta ajustado por los `6` candidatos probados (`n_trials=6`).

---

## 2. Tabla Comparativa de Ablación M0–M5 (Walk-Forward, 4 Folds)

### 2.1 Dirección LONG

| Config | Exp ID | Feats | Brier (mean ± std) ↓ | LogLoss ↓ | AUC ↑ | ECE ↓ | Trades | `E[R]` | Net Return % | Max DD % | Pos-EV Folds | DSR (`n=6`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `M0_Baseline` | `EXP-0001` | 0 | `0.21198 ± 0.00333` | `0.61508` | `0.5000` | `0.01078` | 0 | `+0.0000` | `+0.00%` | `0.00%` | `0.00` | `0.0000` |
| `M1_Technical` | `EXP-0002` | 14 | `0.21207 ± 0.00370` | `0.62067` | `0.5249` | `0.01810` | 23 | `-0.3360` | `-7.65%` | `7.39%` | `0.25` | `0.0122` |
| `M2_TA+Microstructure` | `EXP-0003` | 21 | `0.21214 ± 0.00392` | `0.61865` | `0.5244` | `0.02104` | 32 | `-0.5977` | `-16.77%` | `18.88%` | `0.25` | `0.0012` |
| **`M3_TA+Micro+Derivatives`** *(mejor Brier/AUC)* | **`EXP-0004`** | **24** | **`0.21198 ± 0.00381`** | `0.62143` | **`0.5250`** | `0.01808` | **27** | `-0.4469` | `-10.23%` | `5.49%` | `0.00` | `0.0054` |
| `M4_Full_Context` | `EXP-0005` | 34 | `0.21225 ± 0.00362` | `0.62589` | `0.5226` | `0.01833` | 19 | `-0.2215` | `-2.86%` | `3.53%` | `0.00` | `0.0313` |
| `M5_Full+MarketStructure` | `EXP-0006` | 52 | `0.21257 ± 0.00441` | `0.62501` | `0.5203` | `0.01793` | 21 | `+0.0622` | `+0.67%` | `4.57%` | `0.50` | `0.1326` |

### 2.2 Dirección SHORT

| Config | Exp ID | Feats | Brier (mean ± std) ↓ | LogLoss ↓ | AUC ↑ | ECE ↓ | Trades | `E[R]` | Net Return % | Max DD % | Pos-EV Folds | DSR (`n=6`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`M0_Baseline`** *(mejor global)* | **`EXP-0007`** | **0** | **`0.21547 ± 0.00328`** | **`0.62246`** | `0.5000` | **`0.01621`** | **0** | `+0.0000` | `+0.00%` | `0.00%` | `0.00` | `0.0000` |
| `M1_Technical` | `EXP-0008` | 14 | `0.21683 ± 0.00430` | `0.65316` | **`0.5183`** | `0.02387` | 23 | `-0.6459` | `-13.98%` | `15.57%` | `0.25` | `0.0033` |
| `M2_TA+Microstructure` | `EXP-0009` | 21 | `0.21690 ± 0.00451` | `0.66460` | `0.5169` | `0.02170` | 1 | `+0.2043` | `+0.20%` | `1.40%` | `0.25` | `0.0000` |
| `M3_TA+Micro+Derivatives` | `EXP-0010` | 24 | `0.21743 ± 0.00460` | `0.68363` | `0.5129` | `0.02723` | 24 | `-0.4218` | `-8.66%` | `7.57%` | `0.00` | `0.0069` |
| `M4_Full_Context` | `EXP-0011` | 34 | `0.21704 ± 0.00474` | `0.64897` | `0.5147` | `0.02962` | 22 | `-0.6381` | `-13.56%` | `10.68%` | `0.00` | `0.0033` |
| **`M5_Full+MarketStructure`** *(mejor ML)* | **`EXP-0012`** | **52** | `0.21663 ± 0.00345` | `0.63137` | `0.5170` | `0.02823` | **8** | `-1.4272` | `-9.88%` | `9.88%` | `0.00` | `0.0003` |

### 2.3 Evaluación Honesta del Valor Marginal de Cada Capa (incluyendo `ms_*`)

1. **LONG (`M0 → M5`):**
   - Agregar `deriv_*` (`M3`) recupera el Brier hasta empatar con `M0_Baseline` (`0.21198`) y logra el mayor `AUC` (`0.5250`), pero sin traducirse en rentabilidad económica (`-10.23%`, `E[R] = -0.4469 R`).
   - Agregar `ctx_*` (`M4`) y `ms_*` (`M5`) **deteriora el Brier Score OOS** (`0.21198 → 0.21225 → 0.21257`) y reduce el `AUC` (`0.5250 → 0.5226 → 0.5203`). Aunque `M5` produce un retorno ligeramente positivo (`+0.67%` en 21 trades), su `DSR(6) = 0.1326` confirma que es **estadísticamente indistinguible de ruido aleatorio**.
2. **SHORT (`M0 → M5`):**
   - **Ninguna capa de features logra batir al `M0_Baseline` en Brier ni LogLoss.**
   - Agregar `ms_*` (`M5` vs `M4`) mejora ligeramente el Brier (`0.21704 → 0.21663`) y el LogLoss (`0.64897 → 0.63137`) y reduce la desviación estándar entre folds (`0.00474 → 0.00345`), convirtiéndolo en el mejor modelo ML en SHORT, pero sigue por detrás de `M0_Baseline` (`0.21547`) y pierde en los 8 trades ejecutados (`-9.88%`, `E[R] = -1.4272 R`).
3. **Veredicto sobre `ms_*` (Market Structure Sprint 5):** En esta primera prueba empírica con LightGBM+Isotonic en 15m, **no hay evidencia estadísticamente significativa de que `ms_*` aporte alfa neto OOS**. En LONG empeora el Brier/AUC; en SHORT estabiliza levemente el Brier frente a `M4` sin superar el baseline.

---

## 3. Interpretabilidad: Top 15 Features (Importancia Nativa vs Permutación `neg_brier_score`)

> **Recordatorio (§12):** Los rankings siguientes reflejan únicamente asociación/contribución dentro de los modelos LightGBM evaluados y **no implican causalidad**.

### 3.1 LONG — `M3_TA+Micro+Derivatives` (24 features)

| Rank | Feature (Nativa WF, media ± std) | Imp. Nativa Norm. | Feature (Permutación WF `neg_brier_score`) | Imp. Perm. WF | Feature (Permutación `dev_split val`) | Imp. Perm. `val` |
|---:|---|---:|---|---:|---|---:|
| 1 | `deriv_funding_zscore` | `0.1530 ± 0.0235` | `ta_bb_width` | `+0.000718 ± 0.000685` | `ta_bb_width` | `+0.000568 ± 0.000103` |
| 2 | `deriv_funding_rate` | `0.1519 ± 0.0131` | `deriv_funding_change_24h` | `+0.000127 ± 0.000106` | `deriv_funding_zscore` | `+0.000560 ± 0.000107` |
| 3 | `deriv_funding_change_24h` | `0.1394 ± 0.0157` | `ta_dist_low_24` | `+0.000112 ± 0.000255` | `deriv_funding_rate` | `+0.000184 ± 0.000132` |
| 4 | `ta_volatility_24` | `0.0762 ± 0.0067` | `ta_volatility_24` | `+0.000070 ± 0.000160` | `ta_vwap_dist_24` | `+0.000150 ± 0.000048` |
| 5 | `ta_bb_width` | `0.0757 ± 0.0153` | `ta_dist_ema50` | `+0.000065 ± 0.000204` | `deriv_funding_change_24h` | `+0.000128 ± 0.000090` |
| 6 | `ta_dist_ema50` | `0.0728 ± 0.0093` | `deriv_funding_zscore` | `+0.000058 ± 0.000459` | `ta_ret_16` | `+0.000122 ± 0.000027` |
| 7 | `ta_dist_high_24` | `0.0445 ± 0.0072` | `ta_ret_1` | `+0.000050 ± 0.000040` | `ta_volatility_24` | `+0.000095 ± 0.000033` |
| 8 | `ta_vwap_dist_24` | `0.0388 ± 0.0117` | `ta_body_ratio` | `+0.000039 ± 0.000019` | `ta_rel_volume_20` | `+0.000071 ± 0.000030` |
| 9 | `ta_dist_low_24` | `0.0348 ± 0.0079` | `ta_momentum_16` | `+0.000038 ± 0.000053` | `ta_body_ratio` | `+0.000067 ± 0.000022` |
| 10 | `ta_rel_volume_20` | `0.0300 ± 0.0042` | `ta_rel_volume_20` | `+0.000029 ± 0.000055` | `sm_lower_wick_ratio` | `+0.000040 ± 0.000013` |
| 11 | `sm_ofi_cum_16` | `0.0279 ± 0.0054` | `sm_ofi_cum_4` | `+0.000017 ± 0.000020` | `sm_ofi_cum_16` | `+0.000035 ± 0.000019` |
| 12 | `ta_momentum_16` | `0.0198 ± 0.0019` | `sm_lower_wick_ratio` | `+0.000014 ± 0.000012` | `ta_ret_1` | `+0.000026 ± 0.000017` |
| 13 | `sm_ofi_cum_4` | `0.0196 ± 0.0085` | `ta_ret_16` | `+0.000011 ± 0.000026` | `ta_rsi_14` | `+0.000019 ± 0.000008` |
| 14 | `ta_ret_4` | `0.0170 ± 0.0049` | `ta_rsi_14` | `+0.000006 ± 0.000039` | `sm_ofi_cum_4` | `+0.000016 ± 0.000007` |
| 15 | `sm_upper_wick_ratio` | `0.0170 ± 0.0078` | `sm_avg_trade_size_zscore` | `+0.000003 ± 0.000010` | `ta_dist_low_24` | `+0.000014 ± 0.000039` |

### 3.2 SHORT — Mejor ML: `M5_Full+MarketStructure` (52 features)

| Rank | Feature (Nativa WF, media ± std) | Imp. Nativa Norm. | Feature (Permutación WF `neg_brier_score`) | Imp. Perm. WF | Feature (Permutación `dev_split val`) | Imp. Perm. `val` |
|---:|---|---:|---|---:|---|---:|
| 1 | `deriv_funding_change_24h` | `0.1034 ± 0.0127` | `ta_volatility_24` | `+0.000511 ± 0.000494` | `ta_volatility_24` | `+0.000557 ± 0.000119` |
| 2 | `deriv_funding_zscore` | `0.0892 ± 0.0154` | `ctx_btc_momentum_24h` | `+0.000388 ± 0.000356` | `ms_dist_bear_ob` | `+0.000266 ± 0.000161` |
| 3 | `ctx_btc_momentum_24h` | `0.0723 ± 0.0024` | `deriv_funding_rate` | `+0.000115 ± 0.000378` | `ms_bull_ob_age` | `+0.000221 ± 0.000071` |
| 4 | `deriv_funding_rate` | `0.0712 ± 0.0144` | `ta_dist_high_24` | `+0.000092 ± 0.000072` | `ms_dist_bull_ob` | `+0.000196 ± 0.000061` |
| 5 | `ctx_liquidity_regime_zscore` | `0.0704 ± 0.0078` | `ctx_btc_bull_regime` | `+0.000082 ± 0.000150` | `ta_dist_ema20` | `+0.000162 ± 0.000045` |
| 6 | `ms_dist_bear_ob` | `0.0665 ± 0.0031` | `ctx_vol_regime_pct` | `+0.000070 ± 0.000496` | `ta_dist_ema50` | `+0.000136 ± 0.000065` |
| 7 | `ta_volatility_24` | `0.0548 ± 0.0078` | `sm_ofi_cum_16` | `+0.000065 ± 0.000140` | `deriv_funding_rate` | `+0.000119 ± 0.000065` |
| 8 | `ms_bull_ob_age` | `0.0545 ± 0.0070` | `ms_bear_ob_age` | `+0.000059 ± 0.000108` | `ta_vwap_dist_24` | `+0.000089 ± 0.000020` |
| 9 | `ctx_vol_regime_pct` | `0.0465 ± 0.0044` | `ms_dist_bull_ob` | `+0.000050 ± 0.000203` | `ms_bear_ob_age` | `+0.000077 ± 0.000040` |
| 10 | `ms_dist_bull_ob` | `0.0453 ± 0.0096` | `ta_rel_volume_20` | `+0.000050 ± 0.000073` | `ta_bb_width` | `+0.000077 ± 0.000068` |
| 11 | `ta_bb_width` | `0.0314 ± 0.0062` | `ctx_liquidity_regime_zscore` | `+0.000038 ± 0.000337` | `ta_rel_volume_20` | `+0.000071 ± 0.000037` |
| 12 | `ms_bear_ob_age` | `0.0281 ± 0.0072` | `ta_dist_ema50` | `+0.000022 ± 0.000061` | `ctx_btc_bull_regime` | `+0.000069 ± 0.000072` |
| 13 | `sm_ofi_cum_16` | `0.0274 ± 0.0076` | `ta_dist_ema20` | `+0.000021 ± 0.000033` | `ta_dist_low_24` | `+0.000051 ± 0.000014` |
| 14 | `ta_dist_ema50` | `0.0273 ± 0.0044` | `ta_dist_low_24` | `+0.000020 ± 0.000054` | `ta_body_ratio` | `+0.000025 ± 0.000007` |
| 15 | `ta_dist_high_24` | `0.0227 ± 0.0045` | `ta_vwap_dist_24` | `+0.000019 ± 0.000072` | `ms_dist_last_swing_low` | `+0.000021 ± 0.000012` |

---

## 4. Estabilidad de Importancia entre Folds (`compute_feature_stability`)

| Dirección / Candidato | Tipo de Importancia | Spearman Medio | Spearman Mínimo | Overlap Top-5 | Overlap Top-15 | Top-5 Consenso |
|---|---|---:|---:|---:|---:|---|
| **LONG (`M3`)** | Nativa (splits) | **`0.8912`** | `0.8538` | `83.3%` | `87.8%` | `deriv_funding_rate`, `deriv_funding_zscore`, `deriv_funding_change_24h`, `ta_bb_width`, `ta_dist_ema50` |
| **LONG (`M3`)** | Permutación (`neg_brier`) | **`+0.0143`** | `-0.1878` | `33.3%` | `62.2%` | `ta_bb_width`, `deriv_funding_change_24h`, `ta_body_ratio`, `ta_ret_1`, `ta_dist_low_24` |
| **SHORT (`M5`)** | Nativa (splits) | **`0.9190`** | `0.8932` | `83.3%` | `90.0%` | `deriv_funding_change_24h`, `deriv_funding_zscore`, `ctx_btc_momentum_24h`, `deriv_funding_rate`, `ctx_liquidity_regime_zscore` |
| **SHORT (`M5`)** | Permutación (`neg_brier`) | **`-0.1209`** | `-0.3176` | `26.7%` | `38.9%` | `ta_dist_high_24`, `ctx_btc_momentum_24h`, `ta_volatility_24`, `deriv_funding_rate`, `ms_bear_ob_age` |

**Diagnóstico de estabilidad:** Existe una divergencia reveladora entre la estabilidad **nativa** (Spearman `0.89–0.92`, muy alta porque los árboles particionan repetidamente sobre variables continuas de alta cardinalidad y persistencia temporal como funding y volatilidad) y la estabilidad **fuera de muestra por permutación** (Spearman `+0.014` en LONG y `-0.121` en SHORT, con contribuciones absolutas `< 0.0008` en Brier). Esto demuestra que la contribución predictiva OOS de las features individuales es débil y altamente dependiente del régimen temporal de cada fold.

---

## 5. Registro de Experimentos (`ExperimentTracker`)

Todos los experimentos quedaron persistidos individualmente en `data/experiments/EXP-XXXX.json` y en el log append-only `data/experiments/registry.jsonl` con `test_period="SEALED_NOT_TOUCHED"`, `dataset_version="BTCUSDT_15m_dataset_v1.0"`, `random_seed=42` y `cost_assumptions=CostModel().to_dict()`:

| Exp ID | Dirección | Configuración | Modelo | Brier WF | AUC WF | Trades | `E[R]` |
|---|---|---|---|---:|---:|---:|---:|
| `EXP-0001` | LONG | `M0_Baseline` | `base_rate` | `0.21198` | `0.5000` | 0 | `+0.0000` |
| `EXP-0002` | LONG | `M1_Technical` | `lightgbm` | `0.21207` | `0.5249` | 23 | `-0.3360` |
| `EXP-0003` | LONG | `M2_TA+Microstructure` | `lightgbm` | `0.21214` | `0.5244` | 32 | `-0.5977` |
| `EXP-0004` | LONG | `M3_TA+Micro+Derivatives` | `lightgbm` | `0.21198` | `0.5250` | 27 | `-0.4469` |
| `EXP-0005` | LONG | `M4_Full_Context` | `lightgbm` | `0.21225` | `0.5226` | 19 | `-0.2215` |
| `EXP-0006` | LONG | `M5_Full+MarketStructure` | `lightgbm` | `0.21257` | `0.5203` | 21 | `+0.0622` |
| `EXP-0007` | SHORT | `M0_Baseline` | `base_rate` | `0.21547` | `0.5000` | 0 | `+0.0000` |
| `EXP-0008` | SHORT | `M1_Technical` | `lightgbm` | `0.21683` | `0.5183` | 23 | `-0.6459` |
| `EXP-0009` | SHORT | `M2_TA+Microstructure` | `lightgbm` | `0.21690` | `0.5169` | 1 | `+0.2043` |
| `EXP-0010` | SHORT | `M3_TA+Micro+Derivatives` | `lightgbm` | `0.21743` | `0.5129` | 24 | `-0.4218` |
| `EXP-0011` | SHORT | `M4_Full_Context` | `lightgbm` | `0.21704` | `0.5147` | 22 | `-0.6381` |
| `EXP-0012` | SHORT | `M5_Full+MarketStructure` | `lightgbm` | `0.21663` | `0.5170` | 8 | `-1.4272` |
