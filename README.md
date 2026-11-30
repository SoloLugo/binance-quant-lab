# Binance Quant Lab — Motor de Investigación Cuantitativa para USD-M Futures

Laboratorio de investigación cuantitativa, simulación realista (Backtesting + Paper Trading) y bot de ejecución segura en **Binance Futures Testnet** para **BTCUSDT / ETHUSDT**.

> **Protección de Capital (Mainnet Bloqueado):** El modo **`mainnet`** y cualquier operación con capital real están **bloqueados intencionalmente en código (`PermissionError`)**. El modo predeterminado es **`paper`** con **`DRY_RUN=true`**.

---

## 1. Origen del Proyecto y Conclusión Empírica Real

Este proyecto nació para probar con rigor científico si es viable llevar a **Binance USD-M Futures** la metodología popularizada por **Bill Benter** (quien construyó un modelo probabilístico para carreras de caballos en Hong Kong entre 1986 y 1994) y los fundamentos de probabilidad aplicada del **Prof. John Tsitsiklis (MIT 6.041)**:

1. **Estimar la probabilidad real ($p$)** de que el precio alcance el *Take Profit* antes del *Stop Loss* dentro de un horizonte fijo (*Triple-Barrier Labeling*, `next_open`).
2. **Calibrar esa probabilidad** para que un `60%` predicho ocurra realmente cerca del `60%` de las veces (`Platt` / `Isotonic`, medido con Brier, ECE y MCE).
3. **Decidir únicamente por Valor Esperado neto ($\text{EV}_{\text{net}}$):**
   $$\text{EV}_{\text{net}, R} = p \cdot b - p_{\text{SL}} \cdot 1 + p_{\text{TIMEOUT}} \cdot \mu_{\text{TIMEOUT}} - \text{Costes}(\text{fee, spread, slippage, funding})$$
   Si $\text{EV}_{\text{net}} \ge \text{umbral}$ → opera; si no → **PASA**.
4. **Dimensionar el riesgo con Criterio de Kelly Fraccionado** penalizado por incertidumbre y protegido por límites duros (`RiskEngine`).

### Resultado Honesto sobre Datos Reales (`99,360` velas de 15m, 2024–2026)
Tras eliminar todo *look-ahead bias*, aislar el Test Final Sellado y descontar costes reales ([VALIDATION_REPORT.md](VALIDATION_REPORT.md) y [ABLATION_REPORT.md](ABLATION_REPORT.md)):
- **Veredicto actual (`15m`, `TP=2R/SL=1R`, velas públicas):** **`NO-GO` para capital real.**
- La señal en 15 minutos es demasiado débil (`ROC-AUC ≈ 0.52`) frente a las comisiones Taker + spread + slippage (`LONG M3: -0.45 R / -10.23%`; `SHORT: M0_Baseline sin operar vence a todos los modelos ML`).
- El motor matemático, de calibración, backtesting, riesgo y ejecución ya está listo y verificado (**136/136 tests**). El **Test Final Sellado (`2026-05-29` → `2026-10-31`) sigue 100% intacto** para futuras hipótesis (ej. timeframes `1h`/`4h`, órdenes *Maker*, `Platt Scaling` o *meta-labeling* por eventos).

---

## 2. Mapa de Archivos del Proyecto (Qué Hace Cada Módulo)

Todos los módulos en `src/` están activamente en uso por el pipeline o por la suite de 136 pruebas (no existen archivos muertos):

| Capa | Archivo | Qué hace |
| :--- | :--- | :--- |
| **Configuración y Contratos** | `src/config.py` | Configuración inmutable (`QuantConfig.from_env()`), defaults seguros (`paper`, `DRY_RUN=true`) y bloqueo duro de Mainnet. |
| | `src/contracts.py` | Esquemas de datos compartidos entre capas (`DataManifest`, `LabelSpec`, `CostModel`, `SplitSpec`, `RiskDecision`, `ExperimentRecord`). |
| **1. Datos y Calidad** | `src/download_data.py` | Descarga paralela desde Binance Vision con verificación SHA256 / `.CHECKSUM` y manifiestos JSON. |
| | `src/data_loader.py` | Carga CSVs históricos, normaliza timestamps `ms`/`us` a UTC y genera manifiestos versionados inmutables. |
| | `src/data_quality.py` | **Data Quality Gate** bloqueante: detecta duplicados, gaps, OHLC inválidos, volúmenes negativos y desalineación entre fuentes. |
| **2. Labels, Features y Contexto** | `src/label_engine.py` | Triple-Barrier ejecutable (`next_open`) conservando los 4 estados: `WIN`, `LOSS`, `TIMEOUT` (retorno real) y `AMBIGUOUS` (excluido con sensibilidad). |
| | `src/feature_engine.py` | Familias causales activables (0 `.bfill()`): `ta_*` (técnicos), `sm_*` (proxies de microestructura), `ms_*` (Swings/BOS/CHoCH/FVG/OB/Sweeps causales) y `deriv_*` (funding/derivados). |
| | `src/context_engine.py` | 6 regímenes causales (Market, Volatility, Liquidity, BTC, Altcoin, Derivatives) + control temporal cuádruple (`available_at`) para eventos macro/FOMC. |
| | `src/pipeline.py` | Adaptador unificado `QuantFeaturePipeline` que conecta `FeatureEngine`, `ContextEngine` y `LabelEngine`. |
| **3. Splits, ML y Calibración** | `src/splits.py` | `TemporalDatasetPartitioner`: Walk-Forward purgado con embargo y bóveda del **Test Final Sellado** (`PermissionError` por defecto). |
| | `src/probability_engine.py` | Jerarquía determinista de 5 modelos (`base_rate`, `logistic_regression`, `random_forest`, `gradient_boosting`, `lightgbm`) separados para LONG y SHORT. |
| | `src/calibration_engine.py` | Calibración `none` / `platt` / `isotonic` (sin techo arbitrario `0.75`), ECE, MCE, reliability tables y calibración por régimen. |
| | `src/brain.py` | Adaptador compatible `BenterQuantBrain` (LightGBM determinista + `ProbabilityCalibrator`) serializado en `models/quant_brain.joblib`. |
| **4. Economía, Backtest y Validación** | `src/ev_engine.py` | Cálculo de EV neto descontando fees, spread, slippage, funding y distribución real de `TIMEOUT` (`TimeoutEconomics`). |
| | `src/backtest_engine.py` | Backtest histórico barra a barra con estado aislado, gaps adversos, funding 8h, slippage en TP y escenarios de estrés. |
| | `src/validation.py` | Walk-Forward purgado, Bootstrap CI, Monte Carlo Drawdown, Deflated Sharpe Ratio y análisis por régimen. |
| | `src/ablation.py` | Ablation Studies `M0`–`M4` + importancia nativa, por permutación (`neg_brier_score`) y estabilidad entre folds. |
| | `src/experiment_tracker.py` | Registro trazable `EXP-0001` en JSON + JSONL con hash de commit Git y semilla. |
| **5. Riesgo, Simulación y Ejecución** | `src/risk_engine.py` | Motor de riesgo independiente: Kelly Fraccionado con incertidumbre, topes de riesgo/apalancamiento/drawdown/correlación y kill switch. |
| | `src/monitoring.py` | Journal JSONL de señales, comparación previsto vs. realizado (slippage y gap de EV) y registro de errores. |
| | `src/simulator.py` | Simulador Paper Trading en tiempo real con estado persistente aislado, horizonte dinámico y slippage en TP. |
| | `src/execution_engine.py` | Motor seguro para **Testnet**: `DRY_RUN=true`, cancelación selectiva solo de órdenes propias (`BQL_*`), `entry_time` persistido, idempotencia y rollback en `STOP_MARKET`. |
| **Scripts Principales** | `src/train_ablation.py` | Entrena y exporta el modelo `models/quant_brain.joblib` usando solo validación (sin tocar el Test Final Sellado). |
| | `src/run_empirical_study.py` | Reproduce el estudio empírico completo que genera `VALIDATION_REPORT.md` y `ABLATION_REPORT.md`. |
| | `src/live_testnet_bot.py` | CLI y demonio 24/7 del bot para operar en modo `paper` o `testnet`. |
| **Documentación Científica** | `AUDIT_REPORT.md` | Auditoría técnica inicial (Fase 0). |
| | `DATA_DICTIONARY.md` | Esquema de datos, reglas de calidad y versionado (Fase 1). |
| | `VALIDATION_REPORT.md` | Resultados reales de validación, calibración y robustez (Fase 9). |
| | `ABLATION_REPORT.md` | Resultados reales de ablación `M0`–`M5` e interpretabilidad (Fase 10). |

---

## 3. Instalación y Verificación Rápida

```bash
# 1. Crear entorno virtual e instalar dependencias
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# 2. Verificar que las 136 pruebas automatizadas pasan al 100%
PYTHONPATH=src .venv/bin/pytest -v
```

---

## 4. Configuración del Archivo `.env`

Crea un archivo `.env` en la raíz del repositorio (ignorado por Git):

```env
# --- Modo de ejecución y seguridad ---
EXECUTION_MODE=paper          # 'paper' (predeterminado) o 'testnet'. 'mainnet' está bloqueado.
USE_TESTNET=true              # Obligatorio true (false lanza PermissionError)
DRY_RUN=true                  # true = no envía órdenes reales en Testnet; false = envía órdenes en Testnet
USE_DEMO_TRADING=false        # true si usas llaves de demo.binance.com en vez de testnet.binancefuture.com

# --- Credenciales de Binance Futures Testnet (solo necesarias para --mode testnet) ---
BINANCE_TESTNET_API_KEY=tu_api_key_de_testnet
BINANCE_TESTNET_SECRET=tu_secret_de_testnet

# --- Datos y modelo ---
START_YEAR_MONTH=2024-01
END_YEAR_MONTH=2026-10
RAW_DATA_DIR=data/raw
MODEL_PATH=models/quant_brain.joblib

# --- Parámetros Triple-Barrier, EV y Riesgo ---
TP_MULTIPLE=2.0
SL_MULTIPLE=1.0
HORIZON_BARS=24
ROUNDTRIP_FEE=0.0010
SLIPPAGE_BPS=1.5
HALF_SPREAD_BPS=0.5
EV_MIN_THRESHOLD=0.12
KELLY_FRACTION=0.20
MAX_RISK_PER_TRADE=0.03
MAX_LEVERAGE=5
MAX_DAILY_DRAWDOWN_PCT=0.06
ENABLE_SHORTS=true
INITIAL_PAPER_BALANCE=10000.0
POLL_INTERVAL_SECONDS=15
RANDOM_SEED=42
```

---

## 5. Comandos de Uso Completo

### Paso A — Descargar datos reales y entrenar el modelo
```bash
# 1. Descargar históricos verificados (SHA256) desde Binance Vision
PYTHONPATH=src .venv/bin/python src/download_data.py

# 2. Entrenar y exportar models/quant_brain.joblib (solo sobre validación; Test Sellado intacto)
PYTHONPATH=src .venv/bin/python src/train_ablation.py

# 3. (Opcional) Reproducir el estudio empírico completo (VALIDATION_REPORT.md + ABLATION_REPORT.md)
PYTHONPATH=src .venv/bin/python src/run_empirical_study.py
```

### Paso B — Usar el Bot en Modo `paper` (Simulación en Tiempo Real sin API Keys)
Ideal para probar todo el flujo con cotizaciones reales de mercado y `$10,000 USDT` virtuales:
```bash
# Evaluar una sola vez la última vela cerrada de 15m
PYTHONPATH=src .venv/bin/python src/live_testnet_bot.py --mode paper --once

# Simular en replay acelerado las últimas 500 velas reales
PYTHONPATH=src .venv/bin/python src/live_testnet_bot.py --mode paper --replay-bars 500

# Ejecutar el bot 24/7 en Paper Trading (sincronizado a cierres de 15m UTC)
PYTHONPATH=src .venv/bin/python src/live_testnet_bot.py --mode paper

# Personalizar umbral mínimo de EV (ej. +0.15R)
PYTHONPATH=src .venv/bin/python src/live_testnet_bot.py --mode paper --ev-threshold 0.15
```

### Paso C — Probar el Bot en Binance Futures `testnet` (Dinero Ficticio)
1. Genera tus llaves de prueba en **Binance Futures Testnet** (`testnet.binancefuture.com`) o **Binance Demo Trading** (`demo.binance.com`) y colócalas en `.env` (`BINANCE_TESTNET_API_KEY` y `BINANCE_TESTNET_SECRET`).
2. **Primera prueba en seco (`DRY_RUN=true` en `.env`):** verifica conexión, lectura de velas y cálculo de señales sin colocar órdenes:
   ```bash
   PYTHONPATH=src .venv/bin/python src/live_testnet_bot.py --mode testnet --once
   ```
3. **Ejecución real de órdenes en Testnet:** cambia `DRY_RUN=false` en `.env` (manteniendo `USE_TESTNET=true`) y ejecuta:
   ```bash
   # Una sola evaluación con envío de órdenes en Testnet
   PYTHONPATH=src .venv/bin/python src/live_testnet_bot.py --mode testnet --once

   # Demonio continuo en Testnet
   PYTHONPATH=src .venv/bin/python src/live_testnet_bot.py --mode testnet
   ```
   > Si las credenciales de Testnet son inválidas (`-2015`) o están vacías, el bot conmuta automáticamente a modo `paper`. Si el feed de futuros degrada a Spot/Testnet, pausa nuevas entradas (`DATA_SOURCE_DEGRADED`).

### Paso D — ¿Qué pasa con `mainnet` (Capital Real)?
**`mainnet` está bloqueado intencionalmente en esta versión del proyecto.** Cualquier intento de pasar `--mode mainnet`, `EXECUTION_MODE=mainnet`, `USE_TESTNET=false` o `ALLOW_MAINNET=true` lanza inmediatamente `PermissionError` desde `src/config.py`, `src/execution_engine.py` y `src/live_testnet_bot.py`.

**No se debe desbloquear Mainnet** hasta cumplir este checklist mínimo en una fase futura independiente:
1. Encontrar una hipótesis con **EV neto positivo y estadísticamente significativo** en Walk-Forward (tras costes reales y estrés de slippage).
2. Confirmar el resultado en la **evaluación única sobre el Test Final Sellado**.
3. Superar un periodo prolongado de observación en **Paper Trading** y **Testnet** (`DRY_RUN=false`) verificando concordancia entre EV previsto y R realizado en `TradingMonitor`.
4. Implementar una autorización explícita separada y límites de capital conservadores antes de exponer dinero real.

### Paso E — Uso con Docker
```bash
# Descargar datos y entrenar modelo
docker compose --profile training run --rm trainer

# Levantar el bot 24/7 en modo Paper o Testnet (según .env)
docker compose up -d quant-bot

# Ver logs en tiempo real
docker compose logs -f quant-bot
```
