# Comparação de Perdas de Regressão Quantílica e MSE

Projeto de investigação aplicada (APC — 1.º ano de MEEC) focado na comparação sistemática entre a regressão da média condicional (**MSE / `squared_error`**) e a regressão quantílica (**Pinball Loss** para \(\tau \in \{0.1, 0.5, 0.9\}\)) em dados tabulares contínuos, incluindo a avaliação de intervalos de previsão centrais de 80% (`[q0.1, q0.9]`), cruzamento de quantis, calibração separada das caudas, censura superior e ablação de pré-processamento.

## Pergunta de Investigação

*Em que condições a regressão quantílica oferece vantagens relativamente à minimização tradicional do erro quadrático médio (MSE), tanto na precisão pontual (mediana vs. média) como na quantificação da incerteza preditiva?*

## Conjuntos de Dados

| Chave | Dataset | Fonte | Amostras | Features | Alvo (unidade) | Notas relevantes |
|---|---|---|---:|---:|---|---|
| `concrete` | Concrete Compressive Strength | UCI (ID 165) | 1 030 | 8 | Resistência à compressão (`MPa`) | 25 linhas duplicadas exatas (11 grupos); 9 grupos com mesmas features e `y` distinto |
| `energy` | Energy Efficiency | UCI (ID 242) | 768 | 8 | *Heating Load* `Y1` (`kWh/m²`) | `Y2` (*Cooling Load*) excluído; sem duplicados nem valores omissos |
| `california` | California Housing | scikit-learn | 20 640 | 8 | `MedHouseVal` (`$100k`) | Censura no limite superior em `5.0` (~4,5% do conjunto de teste) |

Divisão fixa **80% treino / 20% teste** (`random_state=42`, índices persistidos em `data/processed/*_split_indices.json`) e `StandardScaler` ajustado exclusivamente nos dados de treino dentro do `Pipeline` (sem *data leakage*).

## Famílias de Modelos (Afinadas por KFold, 5 folds)

Todas as 4 famílias foram afinadas por validação cruzada `KFold(n_splits=5, shuffle=True, random_state=42)` usando a perda nativa de cada variante (`RMSE` para MSE; `Pinball Loss` para \(\tau \in \{0.1, 0.5, 0.9\}\)):

1. **`linear`** — `Ridge` (MSE) vs. `QuantileRegressor(solver="highs")`.
2. **`gbr`** — `GradientBoostingRegressor` (`squared_error` vs. `quantile`).
3. **`hgb`** — `HistGradientBoostingRegressor` (`squared_error` vs. `quantile`, `early_stopping=False`).
4. **`qrf`** — `RandomForestRegressor` (MSE) vs. `QuantileRandomForestRegressor` (Meinshausen, 2006), implementado em `src/models.py` com matriz esparsa CSR de pesos por folha e 0% de cruzamento estrutural.

## Estrutura do Repositório

```text
Quantile_Regression_Losses_APC/
├── data/
│   ├── raw/                  # Ficheiros CSV originais (concrete, energy, california)
│   └── processed/            # Índices reproduzíveis das divisões 80/20 (*_split_indices.json)
├── src/
│   ├── data.py               # Download, carregamento e resumo descritivo dos datasets
│   ├── preprocessing.py      # Divisão treino/teste reproduzível e Pipeline com StandardScaler
│   ├── evaluation.py         # RMSE, MAE, Pinball Loss, PICP, MPIW, cruzamento e ordenação post-hoc
│   ├── models.py             # Construtores das 4 famílias + QuantileRandomForestRegressor
│   ├── experiments.py        # Baseline original (Gradient Boosting sem tuning)
│   ├── tuning.py             # Afinação KFold (5 folds) das 4 famílias nos 3 datasets
│   ├── plots.py              # Visualizações base e comparativas (300 DPI)
│   └── analysis.py           # Análises diagnósticas (caudas, censura, duplicados, ablação)
├── results/
│   ├── metrics/              # CSVs de baseline, tuning, CV, cruzamento e diagnósticos
│   └── figures/              # Figuras finais em alta resolução (300 DPI)
├── report/                   # Apresentação intermédia
├── apontamentos_relatorio.md # Fundamentação teórica (Koenker & Bassett 1978; Meinshausen 2006)
├── requirements.txt          # Dependências Python
└── README.md
```

## Instalação

Ambiente utilizado: **Python 3.13** e **scikit-learn 1.9.1**.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Como Reproduzir

Executar a partir da raiz do projeto:

```powershell
# 1. Descarregar/carregar datasets e gerar dataset_summary.csv
python -m src.data

# 2. Executar o baseline original (GBR sem tuning -> baseline_metrics.csv / baseline_predictions.csv)
python -m src.experiments

# 3. Executar a afinação KFold (5 folds) das 4 famílias nos 3 datasets (~12 min)
python -m src.tuning

# 4. Gerar figuras base e comparativas (300 DPI) a partir dos CSVs guardados
python -m src.plots --mode all

# 5. Executar análises diagnósticas (reutiliza CSVs do tuning, ~1 min)
python -m src.analysis
```

> **Nota:** os resultados completos do *tuning* (`results/metrics/tuned_metrics.csv`, `tuned_predictions.csv`, `cv_results.csv`, `crossing_comparison.csv`) e do *baseline* já estão guardados, permitindo regenerar gráficos (`src.plots`) e análises diagnósticas (`src.analysis`) sem repetir os ~12 minutos de validação cruzada.

## Resumo dos Resultados (Modelos Afinados — Conjunto de Teste)

| Dataset | Modelo | MSE RMSE | q50 RMSE | q50 MAE | Pinball Média | PICP 80% | MPIW 80 | Cruzamento |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Concrete** (`MPa`) | Linear (Ridge/QR) | 9.7964 | 11.0474 | 7.8586 | 2.3711 | 81.1% | 27.17 | 0.00% |
| **Concrete** (`MPa`) | Gradient Boosting | 4.4867 | 4.7907 | 3.3607 | 1.1347 | 63.1% | 9.78 | 15.53% |
| **Concrete** (`MPa`) | **HistGradientBoosting** | **4.4022** | **4.2412** | **2.8166** | **1.1038** | 58.3% | 8.83 | 17.48% |
| **Concrete** (`MPa`) | Random Forest / QRF | 5.5491 | 5.2926 | 3.5446 | 1.2097 | **82.5%** | 13.27 | **0.00%** |
| **Energy** (`kWh/m²`) | Linear (Ridge/QR) | 3.0255 | 3.0896 | 2.1217 | 0.6199 | **77.3%** | 6.70 | 0.00% |
| **Energy** (`kWh/m²`) | Gradient Boosting | 0.4179 | 0.4270 | 0.2903 | **0.1016** | 66.9% | 1.05 | 12.99% |
| **Energy** (`kWh/m²`) | **HistGradientBoosting** | **0.3526** | **0.3868** | **0.2681** | 0.1074 | 54.5% | 1.05 | 18.18% |
| **Energy** (`kWh/m²`) | Random Forest / QRF | 0.5119 | 0.5663 | 0.3834 | 0.1208 | 68.2% | 0.81 | **0.00%** |
| **California** (`$100k`) | Linear (Ridge/QR) | 0.7456 | 0.7636 | 0.5120 | 0.1667 | **79.9%** | 1.63 | 0.12% |
| **California** (`$100k`) | Gradient Boosting | 0.4599 | 0.5068 | 0.3235 | 0.1073 | 74.2% | 0.98 | 2.45% |
| **California** (`$100k`) | **HistGradientBoosting** | **0.4379** | **0.4745** | **0.2959** | **0.0988** | 70.3% | 0.85 | 2.96% |
| **California** (`$100k`) | Random Forest / QRF | 0.4958 | 0.5016 | 0.3048 | 0.1015 | 87.8% | 1.20 | **0.00%** |

## Principais Conclusões Diagnósticas (`src/analysis.py`)

- **Calibração separada das caudas (`tail_calibration.csv`, `tail_calibration.png`):** a sub-cobertura do `GBR` e do `HistGBR` afinados resulta de **intervalos excessivamente estreitos** (sobreajuste na otimização de `Pinball Loss`), que empurram ambas as caudas para dentro — gerando taxas de falha muito acima dos 10% nominais tanto abaixo de `q0.1` (13,6%–26,0%) como acima de `q0.9` (12,4%–19,5%), agravadas por cruzamento de quantis (até 18,2% em *Energy*). Em contraste, `Linear` e `QRF` garantem (praticamente) **0% de cruzamento**, com `QRF` a oferecer o melhor compromisso cobertura/largura em *Concrete* (82,5%, `MPIW = 13,27 MPa`), mas sobre-cobertura em *California* (87,8%).
- **Censura superior no *California Housing* (`california_censoring_analysis.csv`, `california_censoring_impact.png`):** nas 184 observações de teste censuradas (`MedHouseVal >= 5.0`, 4,5%), a cobertura do `GBR` e do `HistGBR` cai drasticamente para **26,1%** e **20,1%** (vs. 76,4% e 72,7% nas não censuradas), e a *Pinball Loss* em \(\tau = 0.9\) quase triplica. A `QRF` mantém **83,2%** de cobertura nos pontos censurados porque atribui `q0.9 >= 5.0` em 83,2% desses casos (vs. 59,2%–63,0% no boosting).
- **Duplicados no *Concrete Strength* (`concrete_duplicates_*.csv`):** as 25 linhas duplicadas exatas agrupam-se em 11 conjuntos (36 linhas). Quatro grupos ficaram divididos entre treino e teste, correspondendo a apenas **6 linhas de teste** (2,9% do teste). Excluindo-as, a alteração nas métricas agregadas é pequena (`q50_rmse` varia entre −0,06 e +0,06 MPa; `mean_quantile_pinball` entre −0,021 e +0,013 MPa; `mse_rmse` baixa 0,10–0,14 MPa em todos os modelos).
- **Ablação de `StandardScaler` nas árvores (`scaler_ablation.csv`):** remover o `StandardScaler` em `GBR`, `HistGBR` e `RF/QRF` com os hiperparâmetros ótimos produz diferenças desprezíveis (`HistGBR` é exatamente invariante em *Energy* e *California*, diferença `0.0`; `|Δ mean_pinball| <= 0.0031` e `|Δ mse_rmse| <= 0.0078` em todos os casos). O scaler foi mantido no protocolo principal apenas por uniformidade com a família linear e com a proposta inicial.

## Referências Principais

- Koenker, R., & Bassett, G. (1978). *Regression Quantiles*. Econometrica, 46(1), 33–50.
- Meinshausen, N. (2006). *Quantile Regression Forests*. Journal of Machine Learning Research, 7, 983–999.
