# VALIDATION REPORT — Binance Quant Lab (Datos Reales de Binance Vision)

**Fecha de generación (UTC):** `2026-11-30T16:25:18+00:00`  
**Script reproducible:** `src/run_empirical_study.py`  
**Artefacto de resultados exactos:** `data/experiments/empirical_study_results.json`  
**Semilla global (`random_state`):** `42`  
**Estado del Test Final Sellado:** **INTACTO (`sealed_test_touched = False`, 0 accesos en LONG y SHORT)**

---

## Veredicto Ejecutivo (Científico y Honesto)

> **VEREDICTO: `NO-GO` PARA DESPLIEGUE EN PRODUCCIÓN / CAPITAL REAL**
>
> La validación empírica rigurosa sobre **99,360 velas reales de 15m** (`2024-01-01` a `2026-10-31`, 34 meses continuos de Binance Vision) demuestra que la configuración actual (`BTCUSDT` 15m, Triple-Barrier `TP=2.0 ATR / SL=1.0 ATR / H=24`, LightGBM + Calibración Isotónica en Walk-Forward, `ev_min_threshold=0.12`) **no exhibe ventaja estadística ni económica neta fuera de muestra (OOS)**.
>
> - En `dev_split`, la señal predictiva es muy débil (`ROC-AUC` entre `0.5156` y `0.5292`); solo `random_forest` supera marginalmente al `base_rate` en Brier Score bruto (`BSS = +0.00023` en LONG, `+0.00268` en SHORT).
> - En Walk-Forward (4 folds purgados con embargo, bloque de desarrollo), **el mejor modelo ML en LONG (`M3_TA+Micro+Derivatives`) obtiene `E[R] = -0.4469 R` (`-10.23%` neto, `P(EV > 0) = 5.0%`, `DSR(6) = 0.0054`)**, y en **SHORT ningún modelo ML supera a `M0_Baseline` en Brier Score** (el mejor ML `M5_Full+MarketStructure` registra `E[R] = -1.4272 R`, `0.0%` win rate en 8 trades, `DSR(6) = 0.0003`).
> - Incluso bajo el escenario optimista de costes bajos (`taker=4bps, half_spread=0.3bps, slippage=0.5bps`), la esperanza neta permanece negativa tanto en LONG (`-0.2566 R`) como en SHORT (`-0.7759 R`).
> - **El Test Final Sellado (`2026-05-29` a `2026-10-31`, 14,904 velas) NO fue tocado** y permanece preservado para futuras iteraciones de investigación.

---

## 1. Calidad de Datos, Trazabilidad y Hashes Reproducibles

Todos los archivos mensuales de Binance Vision (`102/102` archivos con checksum SHA-256 verificado) superaron `DataQualityGate` sin errores ni advertencias.

| Activo / Serie | Versión de Dataset | Filas | Rango Temporal (UTC) | Archivos | Gaps / Velas Faltantes | Duplicados / OHLC Inválido / Outliers | `dataset_hash` (SHA-256) |
|---|---|---:|---|---:|---:|---:|---|
| **BTCUSDT (15m)** | `BTCUSDT_15m_dataset_v1.0` | 99,360 | `2024-01-01T00:00:00Z` → `2026-10-31T23:45:00Z` | 34 | 0 | 0 / 0 / 0 | `3decccc620055fe763a8e70b5e1d17c91cc0fe327a0bd8ff492a784af27703b1` |
| **ETHUSDT (15m)** | `ETHUSDT_15m_dataset_v1.0` | 99,360 | `2024-01-01T00:00:00Z` → `2026-10-31T23:45:00Z` | 34 | 0 | 0 / 0 / 0 | `57fd4e47ed05b536daff71e4862a2453963a16b40d1c62f0c7cd4bf86b98fcfe` |
| **BTCUSDT Funding (8h)** | `binance_vision_um_monthly` | 3,105 | `2024-01-01T00:00:00Z` → `2026-10-31T16:00:00Z` | 34 | N/A | N/A | Verificado vía manifiesto de descarga |

**Alineación cross-asset (`DataQualityGate.validate_alignment`):**
- `passed`: `True`
- `overlap_bars`: `99,360` (`overlap_ratio = 1.000000`)
- `primary_missing_in_context_count`: `0` | `context_missing_in_primary_count`: `0`
- `funding_covers_primary`: `True`
- Estadísticas de Funding Rate (8h): media `+0.00634%` (`6.34e-05`), desviación estándar `8.64e-05`, mínimo `-0.01518%`, máximo `+0.08815%`.

**Manifiestos persistidos:**
- `data/manifests/BTCUSDT_15m_dataset_v1.0.json`
- `data/manifests/ETHUSDT_15m_dataset_v1.0.json`

---

## 2. Distribución de Etiquetas Triple-Barrier y Sensibilidad a `AMBIGUOUS` / `TIMEOUT`

Especificación: `LabelSpec(tp_mult=2.0, sl_mult=1.0, horizon_bars=24, entry_mode="next_open", exclude_ambiguous=True, label_version="v2.0")`.

| Dirección | Filas Totales | Evaluadas | `INCOMPLETE` | `WIN` | `LOSS` | `TIMEOUT` | `AMBIGUOUS` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LONG** | 99,360 | 99,323 | 37 | 30,379 (**30.59%**) | 63,465 (**63.90%**) | 5,088 (**5.12%**) | 391 (**0.39%**) |
| **SHORT** | 99,360 | 99,323 | 37 | 30,755 (**30.96%**) | 63,483 (**63.92%**) | 4,750 (**4.78%**) | 335 (**0.34%**) |

### Análisis de Sensibilidad de `AMBIGUOUS` y Economía Bruta de `TIMEOUT`

| Métrica | LONG | SHORT |
|---|---:|---:|
| Tasa de `WIN` excluyendo `AMBIGUOUS` | `30.71%` (`0.30707`) | `31.07%` (`0.31069`) |
| Tasa de `WIN` si todos `AMBIGUOUS` = `WIN` | `30.98%` (`0.30980`) | `31.30%` (`0.31302`) |
| Tasa de `WIN` si todos `AMBIGUOUS` = `LOSS` | `30.59%` (`0.30586`) | `30.96%` (`0.30965`) |
| **Spread de sensibilidad (`AMBIGUOUS`)** | **0.39 pp** (`0.00394`) | **0.34 pp** (`0.00337`) |
| **`TIMEOUT` retorno medio bruto (`realized_r_gross`)** | **`+0.4943 R`** | **`+0.3910 R`** |
| `TIMEOUT` mediana / std / [P10, P90] (bruto) | `+0.4951 R` / `0.5894 R` / `[-0.300, +1.285] R` | `+0.3688 R` / `0.5908 R` / `[-0.379, +1.197] R` |
| `timeout_share_given_not_tp` (referencia muestra completa) | `7.42%` (`0.07422`) | `6.96%` (`0.06961`) |

**Observación crítica:** La tasa incondicional de `WIN` (~30.6%–31.0%) está por debajo del punto de equilibrio teórico bruto para una relación `2:1` (`33.33%`), debido principalmente a que los eventos `TIMEOUT` (~5% de las operaciones) terminan con retorno medio positivo (`+0.49 R` en LONG, `+0.39 R` en SHORT) pero no alcanzan TP antes de 6 horas. El impacto de `AMBIGUOUS` (< 0.40%) es acotado y no distorsiona las conclusiones.

---

## 3. Particionamiento Temporal, Purging, Embargo y Test Final Sellado

Particionamiento con `TemporalDatasetPartitioner(purge_bars=24, embargo_bars=24, horizon_bars=24, sealed_test_ratio=0.15)` (brecha estricta de `48` velas = `12 horas` entre todos los bloques consecutivos):

| Bloque | Inicio (UTC) | Fin (UTC) | Filas Brutas | Filas Limpias (LONG / SHORT) | Estado |
|---|---|---|---:|---:|---|
| **Train (`dev_split`)** | `2024-01-01T00:00:00+00:00` | `2025-07-24T20:15:00+00:00` | 54,802 | 54,328 / 54,366 | Desarrollo |
| *Purge + Embargo* | *(48 velas = 12h)* | | *48* | — | Excluido |
| **Calibration (`dev_split`)** | `2025-07-25T08:30:00+00:00` | `2025-12-26T00:45:00+00:00` | 14,754 | 14,605 / 14,615 | Desarrollo |
| *Purge + Embargo* | *(48 velas = 12h)* | | *48* | — | Excluido |
| **Validation (`dev_split`)** | `2025-12-26T13:00:00+00:00` | `2026-05-29T05:45:00+00:00` | 14,756 | 14,664 / 14,672 | Desarrollo |
| *Purge + Embargo* | *(48 velas = 12h)* | | *48* | — | Excluido |
| **Test Final Sellado (15%)** | **`2026-05-29T18:00:00+00:00`** | **`2026-10-31T23:45:00+00:00`** | **14,904** | **NO EVALUADO** | **INTACTO (0 accesos)** |

Total bloque de desarrollo: `84,408` velas. Verificación programática al cierre: `len(partitioner_long.sealed_test_access_log) == 0` y `len(partitioner_short.sealed_test_access_log) == 0`.

---

## 4. Comparativa de los 5 Modelos de `ProbabilityEngine` (`dev_split`: `train → val`)

Evaluación sobre las `52` features causales completas (`M4 + ms_*`) entrenadas en `train` y evaluadas en `val` (sin calibración post-hoc):

### LONG (`n_val = 14,664`, tasa positiva en `val` = `29.73%`)

| Modelo | Brier Score ↓ | BSS ↑ | LogLoss ↓ | ROC-AUC ↑ | PR-AUC ↑ | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| `base_rate` | `0.20913` | `+0.00000` | `0.60908` | `0.5000` | `0.2973` | `0.7027` |
| `logistic_regression` | `0.21151` | `-0.01135` | `0.61457` | `0.5157` | `0.3006` | `0.7017` |
| **`random_forest`** *(mejor)* | **`0.20908`** | **`+0.00023`** | **`0.60894`** | `0.5199` | **`0.3086`** | `0.7027` |
| `gradient_boosting` | `0.21000` | `-0.00414` | `0.61085` | `0.5184` | `0.3018` | `0.7023` |
| `lightgbm` | `0.20971` | `-0.00277` | `0.61013` | **`0.5234`** | `0.3039` | `0.7025` |

### SHORT (`n_val = 14,672`, tasa positiva en `val` = `31.23%`)

| Modelo | Brier Score ↓ | BSS ↑ | LogLoss ↓ | ROC-AUC ↑ | PR-AUC ↑ | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| `base_rate` | `0.21478` | `+0.00000` | `0.62095` | `0.5000` | `0.3123` | `0.6877` |
| `logistic_regression` | `0.21601` | `-0.00576` | `0.62376` | `0.5156` | `0.3246` | `0.6852` |
| **`random_forest`** *(mejor)* | **`0.21420`** | **`+0.00268`** | **`0.61958`** | **`0.5292`** | **`0.3351`** | `0.6877` |
| `gradient_boosting` | `0.21642` | `-0.00766` | `0.62430` | `0.5242` | `0.3207` | `0.6808` |
| `lightgbm` | `0.21527` | `-0.00231` | `0.62177` | `0.5261` | `0.3195` | `0.6861` |

**Diagnóstico:** En ambas direcciones, los modelos de boosting (`gradient_boosting`, `lightgbm`) y la regresión logística muestran **BSS negativo** sin calibrar (peor Brier que predecir la tasa base constante), debido a sobreconfianza moderada sobre una relación señal/ruido muy baja (`AUC ≈ 0.52`). Solo `random_forest` (más regularizado por `max_depth=5`, `min_samples_leaf=20`) supera levemente el `base_rate`.

---

## 5. Comparativa de Calibradores (`none`, `platt`, `isotonic`) en `calib → val`

Evaluado para el mejor modelo (`random_forest`) y para `lightgbm` (usado en Walk-Forward):

| Dirección | Modelo Base | Calibrador | Brier ↓ | BSS (vs `calib`) ↑ | LogLoss ↓ | ECE ↓ | MCE ↓ |
|---|---|---|---:|---:|---:|---:|---:|
| **LONG** | `random_forest` | **`none`** *(mejor)* | **`0.20908`** | **`-0.00088`** | **`0.60894`** | **`0.01615`** | `0.41887` |
| LONG | `random_forest` | `platt` | `0.20946` | `-0.00266` | `0.61009` | `0.01852` | `0.27201` |
| LONG | `random_forest` | `isotonic` | `0.21023` | `-0.00636` | `0.61602` | `0.01790` | `1.00000` |
| **LONG** | `lightgbm` | `none` | `0.20971` | `-0.00388` | `0.61013` | `0.02017` | `0.37036` |
| **LONG** | `lightgbm` | **`platt`** *(mejor)* | **`0.20911`** | **`-0.00100`** | **`0.60888`** | `0.01440` | `0.50971` |
| LONG | `lightgbm` | `isotonic` | `0.20935` | `-0.00216` | `0.61341` | `0.01392` | `0.32914` |
| **SHORT** | `random_forest` | **`none`** *(mejor)* | **`0.21420`** | **`+0.00280`** | **`0.61958`** | **`0.00149`** | **`0.00277`** |
| SHORT | `random_forest` | `platt` | `0.21461` | `+0.00090` | `0.62056` | `0.00536` | `0.02951` |
| SHORT | `random_forest` | `isotonic` | `0.21452` | `+0.00129` | `0.62034` | `0.00475` | `0.14695` |
| **SHORT** | `lightgbm` | `none` | `0.21527` | `-0.00220` | `0.62177` | `0.01313` | `0.38439` |
| **SHORT** | `lightgbm` | **`platt`** *(mejor)* | **`0.21451`** | **`+0.00135`** | **`0.62029`** | `0.00440` | **`0.04200`** |
| SHORT | `lightgbm` | `isotonic` | `0.21598` | `-0.00550` | `0.64901` | `0.00424` | `0.82500` |

### Tablas de Fiabilidad (Reliability Tables — Bins no vacíos)

**`lightgbm` + `platt` (LONG):**

| Bin Prob. | `n` | Predicción Media | Frecuencia Empírica | `|Gap|` |
|---|---:|---:|---:|---:|
| `[0.1, 0.2)` | 58 | `0.1910` | `0.2241` | `0.0331` |
| `[0.2, 0.3)` | 8,830 | `0.2744` | `0.2883` | `0.0140` |
| `[0.3, 0.4)` | 5,654 | `0.3245` | `0.3131` | `0.0114` |
| `[0.4, 0.5)` | 120 | `0.4204` | `0.2500` | `0.1704` |
| `[0.5, 0.6)` | 2 | `0.5097` | `0.0000` | `0.5097` |

**`lightgbm` + `platt` (SHORT):**

| Bin Prob. | `n` | Predicción Media | Frecuencia Empírica | `|Gap|` |
|---|---:|---:|---:|---:|
| `[0.2, 0.3)` | 1,327 | `0.2907` | `0.2487` | `0.0420` |
| `[0.3, 0.4)` | 13,345 | `0.3193` | `0.3186` | `0.0007` |

**Hallazgo clave de calibración:** Para `lightgbm`, **Platt Scaling supera consistentemente a Isotonic Regression** en Brier, LogLoss y estabilidad de cola (en SHORT, `isotonic` infla el LogLoss de `0.62177` a `0.64901` y MCE a `0.82500` por escalones sobreajustados en el extremo superior). Además, las probabilidades calibradas se concentran casi totalmente en `[0.20, 0.40]`; los pocos puntos en `[0.40, 0.60]` muestran sobreestimación severa (`0.4204` predicho vs `0.2500` real en LONG).

### Calibración por Régimen (`lightgbm` + `platt` en `val`)

| Régimen | Estado | LONG (`n` / Brier / ECE / MCE) | SHORT (`n` / Brier / ECE / MCE) |
|---|---|---|---|
| `ctx_btc_bull_regime` | `0` (Bear/No-Bull) | `7,619` / `0.20984` / `0.00439` / `0.21579` | `7,624` / `0.21616` / `0.00089` / `0.00089` |
| `ctx_btc_bull_regime` | `1` (Bull) | `7,045` / `0.20832` / `0.00692` / `0.13049` | `7,048` / `0.21272` / `0.00820` / `0.00820` |
| `ctx_vol_regime_state` | `0.0` (Baja Vol.) | `5,517` / `0.21721` / `0.01804` / `0.81583` | `5,510` / `0.21455` / `0.00905` / `0.00905` |
| `ctx_vol_regime_state` | `1.0` (Vol. Normal) | `4,433` / `0.21008` / `0.00868` / `0.25752` | `4,436` / `0.21962` / `0.00850` / `0.00850` |
| `ctx_vol_regime_state` | `2.0` (Alta Vol.) | `4,714` / `0.19871` / `0.01624` / `0.17813` | `4,726` / `0.20967` / `0.01108` / `0.01108` |

---

## 6. Validación Walk-Forward por Fold (4 Folds Expansivos Purgados)

Configuración: `n_splits=4`, `model=lightgbm`, `calibration=isotonic`, `CostModel()` base (`taker=5bps`, `half_spread=0.5bps`, `slippage=1.5bps`, `funding_8h=1bp`), `ev_min_threshold=0.12`, `risk_per_trade_pct=1.0%`, `initial_balance=10,000 USDT`.

### LONG — Mejor candidato WF: `M3_TA+Micro+Derivatives` (`EXP-0004`, 24 features)

| Fold | Train (n) | Calib (n) | Val (n) | Brier | LogLoss | AUC | ECE | Señales | Trades | `E[R]` | Retorno % | Max DD % | Win Rate % |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | `2024-01-01..2024-11-03` (29,355) | `2024-11-04..2024-12-23` (4,761) | `2024-12-24..2025-03-26` (8,811) | `0.21781` | `0.63783` | `0.5123` | `0.01533` | 5 | 4 | `-0.6786` | `-1.96%` | `2.72%` | `25.0%` |
| **1** | `2024-01-01..2025-03-26` (43,023) | `2025-03-27..2025-05-15` (4,734) | `2025-05-16..2025-08-16` (8,813) | `0.21194` | `0.61725` | `0.5097` | `0.01926` | 30 | 9 | `-0.7015` | `-5.48%` | `5.49%` | `22.2%` |
| **2** | `2024-01-01..2025-08-16` (56,666) | `2025-08-16..2025-10-05` (4,745) | `2025-10-06..2026-01-06` (8,789) | `0.21096` | `0.62588` | `0.5397` | `0.02055` | 65 | 14 | `-0.2171` | `-3.13%` | `4.85%` | `35.7%` |
| **3** | `2024-01-01..2026-01-06` (70,294) | `2026-01-06..2026-02-25` (4,725) | `2026-02-26..2026-05-29` (8,840) | `0.20720` | `0.60474` | `0.5384` | `0.01717` | 0 | 0 | `0.0000` | `0.00%` | `0.00%` | `0.0%` |
| **Agregado** | — | — | — | **`0.21198`** | **`0.62143`** | **`0.5250`** | **`0.01808`** | **100** | **27** | **`-0.4469`** | **`-10.23%`** | **`5.49%`** | — |

### SHORT — Mejor candidato global: `M0_Baseline` (`EXP-0007`, 0 trades) | Mejor ML: `M5_Full+MarketStructure` (`EXP-0012`, 52 features)

En SHORT, **`M0_Baseline`** (`Brier = 0.21547`, `LogLoss = 0.62246`, `ECE = 0.01621`, `0` trades) venció a todos los modelos ML en Brier Score. A continuación el detalle por fold del mejor candidato ML (`M5_Full+MarketStructure`):

| Fold | Train (n) | Calib (n) | Val (n) | Brier | LogLoss | AUC | ECE | Señales | Trades | `E[R]` | Retorno % | Max DD % | Win Rate % |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **0** | `2024-01-01..2024-11-03` (29,286) | `2024-11-04..2024-12-23` (4,740) | `2024-12-24..2025-03-26` (8,801) | `0.21219` | `0.62024` | `0.5128` | `0.03115` | 0 | 0 | `0.0000` | `0.00%` | `0.00%` | `0.0%` |
| **1** | `2024-01-01..2025-03-26` (42,923) | `2025-03-27..2025-05-15` (4,729) | `2025-05-16..2025-08-16` (8,770) | `0.22135` | `0.64682` | `0.5030` | `0.02544` | 15 | 8 | `-1.4272` | `-9.88%` | `9.88%` | `0.0%` |
| **2** | `2024-01-01..2025-08-16` (56,518) | `2025-08-16..2025-10-05` (4,739) | `2025-10-06..2026-01-06` (8,760) | `0.21815` | `0.63760` | `0.5219` | `0.02334` | 0 | 0 | `0.0000` | `0.00%` | `0.00%` | `0.0%` |
| **3** | `2024-01-01..2026-01-06` (70,109) | `2026-01-06..2026-02-25` (4,729) | `2026-02-26..2026-05-29` (8,815) | `0.21482` | `0.62083` | `0.5303` | `0.03297` | 0 | 0 | `0.0000` | `0.00%` | `0.00%` | `0.0%` |
| **Agregado** | — | — | — | **`0.21663`** | **`0.63137`** | **`0.5170`** | **`0.02823`** | **15** | **8** | **`-1.4272`** | **`-9.88%`** | **`9.88%`** | **`0.0%`** |

---

## 7. Robustez Estadística: Bootstrap CI, Monte Carlo Drawdown y Deflated Sharpe Ratio

| Métrica de Robustez | LONG (`M3_TA+Micro+Derivatives`, `n=27`) | SHORT (`M5_Full+MarketStructure`, `n=8`) | SHORT (`M0_Baseline`, `n=0`) |
|---|---:|---:|---:|
| **Bootstrap `mean_r`** | `-0.4469 R` | `-1.4272 R` | `0.0000 R` |
| **Bootstrap IC 95% (`[ci_low, ci_high]`)** | **`[-0.9485, +0.1062] R`** | **`[-1.6449, -1.2880] R`** | `[0.0000, 0.0000] R` |
| **Bootstrap `P(E[R] > 0)`** | **`5.0%` (`0.050`)** | **`0.0%` (`0.000`)** | `0.0%` |
| **Monte Carlo Max DD Mediana** | `14.15%` | `10.82%` | `0.00%` |
| **Monte Carlo Max DD P95 / P99** | `22.07%` / `25.26%` | `12.28%` / `12.64%` | `0.00%` / `0.00%` |
| **Monte Carlo `P(Ruina >= 20% DD)`** | `11.80%` | `0.00%` *(solo 8 trades)* | `0.00%` |
| **Sharpe Observado (por trade)** | `-0.3106` | `-4.6826` | `0.0000` |
| **DSR (`n_trials = 1`)** | `0.0807` | `0.0010` | `0.0000` |
| **DSR (`n_trials = 6`, ablación M0–M5)** | **`0.0054`** *(E[max SR]=0.2550)* | **`0.0003`** *(E[max SR]=0.4914)* | `0.0000` |

---

## 8. Análisis por Régimen de Mercado (`analyze_by_regime` sobre Trades OOS)

### LONG (`M3_TA+Micro+Derivatives`, 27 trades OOS)

| Dimensión de Régimen | Estado | Trades | Win Rate % | `E[R]` | Net PnL (USDT) | Profit Factor |
|---|---|---:|---:|---:|---:|---:|
| `ctx_market_regime` | `-1` (Bearish) | 16 | `31.25%` | `-0.3515` | `-492.39` | `0.633` |
| `ctx_market_regime` | `0` (Sideways) | 3 | `33.33%` | `-0.3325` | `-100.62` | `0.599` |
| `ctx_market_regime` | `1` (Bullish) | 8 | `25.00%` | `-0.6807` | `-463.73` | `0.412` |
| `ctx_vol_regime_state` | `0.0` (Baja) | 3 | `0.00%` | `-1.5899` | `-393.45` | `0.000` |
| `ctx_vol_regime_state` | `1.0` (Normal) | 9 | `44.44%` | `-0.0697` | `-1.84` | `0.997` |
| `ctx_vol_regime_state` | `2.0` (Alta) | 15 | `26.67%` | `-0.4447` | `-661.45` | `0.508` |
| `ctx_deriv_funding_regime` | `0.0` (Neutral) | 27 | `29.63%` | `-0.4469` | `-1,056.74` | `0.556` |

### SHORT (`M5_Full+MarketStructure`, 8 trades OOS)

Todos los 8 trades ocurrieron en `ctx_market_regime = -1` (Bearish) y `ctx_deriv_funding_regime = 0.0` (Neutral), distribuidos entre `ctx_vol_regime_state = 1.0` (4 trades, `E[R] = -1.5260`, `-472.86 USDT`) y `2.0` (4 trades, `E[R] = -1.3284`, `-514.73 USDT`), todos perdedores (`0.0%` win rate, `-987.58 USDT`).

---

## 9. Sensibilidad a Costes de Ejecución (Low / Base / Stress)

Escenarios evaluados sobre los mismos 4 folds Walk-Forward:
- **Low:** `taker_fee_rate=0.0004`, `half_spread_bps=0.3`, `slippage_bps=0.5`
- **Base:** `CostModel()` (`taker_fee_rate=0.0005`, `half_spread_bps=0.5`, `slippage_bps=1.5`)
- **Stress:** `taker_fee_rate=0.0006`, `half_spread_bps=1.0`, `slippage_bps=5.0`

| Dirección / Modelo | Escenario | Trades | `E[R]` | Net Return % | Max DD % | Fees (USDT) | Funding (USDT) | Slippage (USDT) | Bootstrap IC 95% | `P(EV > 0)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **LONG (`M3`)** | Low | 50 | `-0.2566` | `-11.51%` | `8.68%` | `1,121.75` | `8.94` | `184.72` | `[-0.638, +0.145]` | `0.105` |
| **LONG (`M3`)** | Base | 27 | `-0.4469` | `-10.23%` | `5.49%` | `705.86` | `1.77` | `248.75` | `[-0.948, +0.106]` | `0.050` |
| **LONG (`M3`)** | Stress | 13 | `-0.5685` | `-6.70%` | `4.15%` | `423.07` | `1.51` | `387.79` | `[-1.308, +0.341]` | `0.079` |
| **SHORT (`M5`)** | Low | 19 | `-0.7759` | `-13.05%` | `9.88%` | `395.23` | `-3.57` | `64.21` | `[-1.235, -0.243]` | `0.005` |
| **SHORT (`M5`)** | Base | 8 | `-1.4272` | `-9.88%` | `9.88%` | `236.11` | `0.00` | `82.62` | `[-1.645, -1.288]` | `0.000` |
| **SHORT (`M5`)** | Stress | 7 | `-1.4626` | `-9.80%` | `9.80%` | `219.17` | `0.00` | `200.89` | `[-1.569, -1.386]` | `0.000` |

**Conclusión de costes:** El filtro `EVEngine` reduce el número de trades al aumentar los costes (`50 → 27 → 13` en LONG), lo cual valida el mecanismo defensivo del motor económico; sin embargo, **los costes no son el único problema**: las probabilidades calibradas con `isotonic` sobrestiman la cola superior, provocando que incluso los trades que superan `EV >= +0.12 R` tengan esperanza realizada negativa bajo cualquier régimen de comisiones.

---

## 10. Conclusiones Científicas y Recomendaciones para la Siguiente Iteración

1. **Éxito de la infraestructura de validación:** El pipeline completo (`DataQualityGate`, `LabelEngine`, `TemporalDatasetPartitioner`, `ProbabilityEngine`, `CalibrationEngine`, `EVEngine`, `BacktestEngine`, `ExperimentTracker`) demostró 100% de integridad, cero look-ahead, cero fugas y **0 accesos al Test Final Sellado**.
2. **Diagnóstico raíz del fallo de edge:**
   - En 15m (`BTCUSDT`), la señal predictiva de `P(TP antes que SL)` es marginal (`AUC ≈ 0.52`).
   - `IsotonicRegression` sobre `calib` (~4,740 barras por fold) genera escalones ruidosos en la cola derecha (`MCE` de hasta `0.825–1.000`), engañando al filtro `EVEngine` para disparar trades falsamente positivos.
   - `Platt Scaling` mostró calibración sustancialmente superior para `lightgbm` en `dev_split` (reduciendo Brier, LogLoss y MCE).
3. **Próximos pasos recomendados (manteniendo el Test Final Sellado intacto):**
   - Sustituir `isotonic` por `platt` en Walk-Forward y evaluar `random_forest` (único modelo con `BSS > 0` en LONG y SHORT).
   - Evaluar horizontes más amplios (`1h` / `4h`) donde el ratio `ATR / costes_roundtrip` sea 2x–4x mayor que en `15m`.
   - Explorar etiquetas condicionadas a eventos (meta-labeling sobre triggers estructurales o rupturas de volatilidad) en lugar de clasificar cada vela de 15 minutos incondicionalmente.
