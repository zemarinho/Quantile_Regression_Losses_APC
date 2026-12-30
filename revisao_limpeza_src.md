# Revisão de Código e Oportunidades de Limpeza — `src/`

> **Nota:** Os itens **P0** e **P1** já foram aplicados e verificados (com equivalência confirmada face aos resultados guardados em `results/` e `report/`). Os itens **P2** permanecem opcionais e não foram alterados.

## Resumo Executivo

De um modo geral, o *pipeline* científico em `src/` está **bem estruturado, modular, sem *data leakage*, bem tipado** (`from __future__ import annotations`) e bem documentado com *docstrings* claras.

- **Dimensão total:** 11 ficheiros `.py` somam **5 937 linhas**, das quais **2 098 linhas (35,3%)** pertencem exclusivamente aos dois geradores de apresentações `.pptx` (`generate_presentation.py` e `generate_final_presentation.py`).
- **Natureza das oportunidades encontradas:**
  1. **Limpeza imediata (risco zero):** remover ficheiros vazios/caches rastreados indevidamente pelo Git e eliminar imports, constantes, parâmetros e variáveis mortas.
  2. **Refatoração estrutural (opcional / esforço médio):** reduzir duplicação significativa entre os geradores de apresentações, as rotinas de visualização, as fábricas de estimadores e as validações de DataFrames.
  3. **Pequenas melhorias de robustez e clareza:** reduzir efeitos secundários no `import`, melhorar coesão entre módulos e documentar valores sentinela/decisões de paralelismo.

---

## Inventário de `src/`

| Ficheiro | Linhas | Função principal |
|---|---:|---|
| `src/data.py` | 297 | Download, carregamento e resumo descritivo dos datasets |
| `src/preprocessing.py` | 78 | Divisão treino/teste 80/20 reproduzível e `Pipeline` com `StandardScaler` |
| `src/evaluation.py` | 197 | Métricas (RMSE, MAE, Pinball Loss, PICP, MPIW, cruzamento e ordenação *post-hoc*) |
| `src/models.py` | 364 | Construtores das 4 famílias + `QuantileRandomForestRegressor` (Meinshausen, 2006) |
| `src/experiments.py` | 184 | *Baseline* original (`GradientBoostingRegressor` sem *tuning*) |
| `src/tuning.py` | 544 | Afinação `KFold` (5 folds) das 4 famílias nos 3 datasets |
| `src/plots.py` | 1 097 | Figuras base e comparativas (300 DPI) |
| `src/analysis.py` | 1 078 | Análises diagnósticas (caudas, censura, duplicados, ablação) + 2 figuras (300 DPI) |
| `src/generate_presentation.py` | 613 | Geração da apresentação intermédia (`.pptx`) |
| `src/generate_final_presentation.py` | 1 485 | Geração da apresentação final + *backups* (`.pptx`) |
| `src/processing.py` | 0 | Ficheiro vazio (*placeholder* do commit inicial `62c4e77`) |
| **Total** | **5 937** | — |

**Artefactos rastreados indevidamente no Git dentro de `src/`:**

- `src/.ipynb_checkpoints/data-checkpoint.py` e `src/.ipynb_checkpoints/plots-checkpoint.py`
- `src/__pycache__/data.cpython-313.pyc`
- `src/__pycache__/evaluation.cpython-313.pyc` *(atualmente `modified` no `git status`)*
- `src/__pycache__/experiments.cpython-313.pyc`
- `src/__pycache__/models.cpython-313.pyc` *(atualmente `modified` no `git status`)*

---

## 1. Limpeza Imediata (Risco Zero / Alto Ganho)

### 1.1 Ficheiros desnecessários e artefactos rastreados no Git

| Alvo | Problema | Ação sugerida |
|---|---|---|
| `src/processing.py` | Ficheiro de 0 bytes, sem qualquer referência no repositório (provável erro de digitação de `preprocessing.py` no commit `62c4e77`). | `git rm src/processing.py` |
| `src/.ipynb_checkpoints/` | Ficheiros de checkpoint do Jupyter rastreados apesar de `.ipynb_checkpoints/` constar no `.gitignore` (linha 14). | `git rm -r src/.ipynb_checkpoints` |
| `src/__pycache__/*.pyc` | 4 ficheiros compilados `.pyc` rastreados apesar de `__pycache__/` e `*.py[cod]` constarem no `.gitignore` (linhas 2–3), poluindo o `git status`. | `git rm --cached -r src/__pycache__` |

### 1.2 Imports, constantes, parâmetros e código morto

| Ficheiro | Linha(s) | Item | Observação |
|---|---|---|---|
| `src/preprocessing.py` | 6 | `from pathlib import Path` | Import não utilizado no módulo. |
| `src/analysis.py` | 59 | `FAMILY_COLORS` | Importado de `src.plots` mas nunca utilizado em `analysis.py`. |
| `src/plots.py` | 38 | `PALETTE["reference"]` | Chave definida e nunca referenciada (as linhas de referência usam cores hex literais como `"#444444"`, `"#222222"` e `"#111111"`). |
| `src/tuning.py` | 143, 172, 202–203 | `best_fold_means`, `"cv_selection_mean_pinball"`, `"cv_selection_std_pinball"` | Calculadas/adicionadas a `meta_by_key` em `_tune_qrf_quantiles`, mas nunca lidas nem persistidas nos CSVs. |
| `src/generate_presentation.py` | 191, 200 | Parâmetro `dark: bool = False` em `add_footer()` | Nunca é passado como `True`, e a linha 193 (`color = MUTED`) ignora-o completamente. |
| `src/generate_presentation.py` | 253, 262, 264–265 | `con_bottom` e chaves `"cal_capped_n"`, `"con_top_above"`, `"con_bottom_cov"` | Calculadas e devolvidas por `load_facts()`, mas nunca usadas em nenhum slide. |
| `src/generate_final_presentation.py` | 46 | `ORANGE_LIGHT = RGBColor(0xF5, 0x9E, 0x0B)` | Constante definida e nunca utilizada. |
| `src/generate_final_presentation.py` | 373–374 | `label_left := FOOTER_TEXT` + `del label_left` | *Walrus operator* e `del` desnecessários em `add_footer()`; basta passar `FOOTER_TEXT` diretamente. |
| `src/generate_final_presentation.py` | 92, 110–113, 122–124 e 520, 538–541, 550–552 | 8 chaves em `EXPECTED_FACTS` / `facts` | `n_test_california`, `boost_lower_miss_min`, `boost_lower_miss_max`, `boost_upper_miss_min`, `boost_upper_miss_max`, `cal_censored_gbr_q90_ratio`, `cal_censored_hgb_q90_ratio` e `hgb_scaler_strict_invariant` são validadas mas nunca interpoladas em slides. São úteis como verificação de consistência com o relatório — recomenda-se separá-las/documentá-las explicitamente como asserções de auditoria. |

---

## 2. Duplicação de Código e Oportunidades de Refatoração (Médio Esforço)

### 2.1 Geradores de apresentações (`generate_presentation.py` e `generate_final_presentation.py`)

- **Duplicação de ~200+ linhas** de paleta visual (`NAVY`, `ORANGE`, `BACKGROUND`, `CARD_FILL`, `CARD_BORDER`, `FORMULA_FILL`, `TEXT_COLOR`, `MUTED`, `SUBTITLE_COLOR`, `WHITE`), regex `_TOKEN_RE` e *helpers* de PowerPoint (`add_rich_text`, `set_bullet`, `add_textbox`, `add_bullets`, `add_card`, `add_rect`, `add_picture_fit`, `new_slide`, `add_title`, `add_card_header`).
- **Redefinição de caminhos:** ambos redefinem `ROOT_DIR`, `FIGURES_DIR` e `METRICS_DIR` em vez de importar de `src.data` e `src.plots`.
- **Organização:** estes dois ficheiros representam **35,3% das linhas de `src/`**, mas não pertencem ao *pipeline* científico (e nem figuram na árvore de `src/` no `README.md`).
- **Sugestão:** extrair os estilos e *helpers* comuns para um módulo partilhado (ex.: `pptx_utils.py`) e, opcionalmente, mover os geradores para `scripts/slides/` (ou `src/presentations/`).

### 2.2 Visualizações (`src/plots.py` e `src/analysis.py`)

- **Gráficos de intervalos quase idênticos:** `plot_prediction_intervals_for_dataset` (`src/plots.py`, L291–427) e `plot_best_model_intervals` (`src/plots.py`, L898–1037) duplicam ~130 linhas de desenho (faixa `[q0.1, q0.9]`, mediana, pontos cobertos/descobertos, linha de censura, legenda manual). Podem partilhar um *helper* `_render_prediction_intervals(...)`.
- **Micro-duplicação recorrente:**
  - Padrão de anotação de barras com caixa branca (`ax.annotate(..., bbox=...)`) repetido em várias funções de `plots.py` e `analysis.py` -> extrair `_annotate_bars(...)`.
  - Bloco `output_path.parent.mkdir(parents=True, exist_ok=True)` + `fig.savefig(..., dpi=DPI, bbox_inches="tight")` + `plt.close(fig)` repetido em todas as funções de gráfico -> extrair `save_figure(fig, output_path)`.
- **Acoplamento a função privada:** `src/analysis.py` (L63) importa `_configure_style` (privada) de `src.plots`, e contém ~280 linhas de código de visualização (`plot_tail_calibration` L669–815 e `plot_california_censoring_impact` L818–925).
- **Sugestão:** renomear `_configure_style` para `configure_plot_style` (pública) e, para maior separação de responsabilidades, considerar mover as 2 funções de plot diagnósticas para `src/plots.py`.

### 2.3 Fábrica de estimadores duplicada (`src/models.py` e `src/analysis.py`)

- `build_gbr_pipeline` (`src/models.py`, L50–71) duplica o ramo `"gbr"` de `build_model_pipeline` (`src/models.py`, L264–327) -> pode delegar diretamente para `build_model_pipeline("gbr", loss=loss, alpha=alpha, **gbr_overrides)`.
- `_fit_predict_without_scaler` (`src/analysis.py`, L584–663) reimplementa manualmente a instanciação de `GradientBoostingRegressor`, `HistGradientBoostingRegressor`, `RandomForestRegressor` e `QuantileRandomForestRegressor`.
- **Sugestão:** extrair `build_estimator(family, loss, alpha, **overrides)` em `src/models.py`, fazer `build_model_pipeline` envolvê-la com `build_preprocessing_pipeline(...)`, e reutilizar `build_estimator` diretamente na ablação sem scaler em `analysis.py`.

### 2.4 Validação de DataFrames, `pred_df` e métricas de subconjuntos

- **Validação de `NaN`/`inf` repetida** em três sítios:
  - `src/experiments.py` (L115–121) — apenas `NaN`.
  - `src/tuning.py` (L442–449) — apenas `NaN` (com lista de colunas).
  - `src/analysis.py` (`_assert_no_nan_or_inf`, L83–89) — versão mais completa (`NaN` e `inf`).
  - *Sugestão:* centralizar `assert_no_nan_or_inf` num módulo comum e reutilizar nos três scripts.
- **Construção de `pred_df` duplicada** entre `src/experiments.py` (L76–91) e `src/tuning.py` (L306–326) (colunas base, `interval_width`, `is_covered`, `has_crossing`).
- **Métricas de subconjuntos manuais:** `analyze_california_censoring` (`src/analysis.py`, L223–300) e `_subset_eval_metrics` (`src/analysis.py`, L434–459) recalculam manualmente métricas individuais (`rmse`, `mae`, `pinball`, `picp`, `mpiw`, `crossing`) que já estão agregadas em `evaluate_predictions` / `evaluate_predictions_with_sorting` (`src/evaluation.py`).

---

## 3. Pequenas Melhorias de Robustez, Clareza e Organização (Opcional)

- **Efeitos secundários no `import`:**
  - `src/data.py` (L20–22) e `src/plots.py` (L26) executam `.mkdir(parents=True, exist_ok=True)` no momento do `import`, o que é redundante porque as funções de gravação já chamam `.mkdir(...)`.
  - `src/generate_final_presentation.py` (L21) chama `matplotlib.use("Agg")` ao nível do módulo; idealmente deveria estar dentro de `make_loss_figure` ou `main`.
- **Coesão dos índices de divisão treino/teste:** mover `_load_split_indices` de `src/analysis.py` (L70–79) para `src/preprocessing.py` como `load_split_indices`, ficando junto de `split_train_test`.
- **Exceções silenciosas no download (`src/data.py`, L137, L141, L162):** os blocos `except Exception:` nos *fallbacks* UCI/OpenML não registam qualquer aviso. Adicionar `warnings.warn(...)` ou `logging.warning(...)` facilita a depuração se uma fonte externa falhar.
- **Comentários de intenção recomendados:**
  - `src/tuning.py` (L341): `"alpha": model_spec.alpha if model_spec.alpha is not None else -1.0` — explicar explicitamente que `-1.0` é um valor sentinela para MSE em `cv_results.csv` (para passar na verificação de `NaN`).
  - `src/models.py` (L308 vs. L316): explicar o motivo de `n_jobs=1` em `RandomForestRegressor` (evita paralelismo aninhado dentro de `GridSearchCV(n_jobs=-1)`) vs. `n_jobs=-1` em `QuantileRandomForestRegressor` (executado em loop CV manual em `tuning.py`).
- **Asserções *hardcoded* em `src/analysis.py` (L317 e L369):** `len(train_idx) != 824 or len(test_idx) != 206` e `excess_total != 25` assumem os valores exatos do split 80/20 atual do Concrete. Se o *split* alguma vez mudar, estas verificações falharão — vale a pena assinalar ou derivar os tamanhos de `TEST_SIZE`.
- **Redundância menor em `src/evaluation.py`:** `evaluate_predictions` e `evaluate_predictions_with_sorting` revalidam os mesmos arrays via `_to_1d_float` em cada sub-chamada `compute_*`. O impacto de desempenho é negligenciável; fica apenas como nota técnica.
- **Empacotamento e documentação:** adicionar um `src/__init__.py` vazio para consistência com ferramentas/linters e atualizar a árvore de ficheiros de `src/` no `README.md` caso os geradores de apresentação sejam mantidos ou movidos.

---

## 4. O Que Não Recomendo Alterar Agora

Se o relatório final e a apresentação já estiverem fechados/validados, **não recomendo alterar**:

- A lógica de modelação (`QuantileRandomForestRegressor`, grelhas de `get_param_grid`, `RANDOM_STATE = 42`, `evaluate_predictions_with_sorting`).
- Os ficheiros CSV em `results/metrics/` ou as figuras em `results/figures/` já produzidos.

Isto garante **100% de reprodutibilidade** dos números e conclusões já reportados no relatório e nos slides.

---

## 5. Plano de Ação Sugerido (Por Prioridade)

### P0 — Limpeza imediata (~5 min, risco zero)
- [x] Remover `src/processing.py` (`git rm src/processing.py`).
- [x] Remover `src/.ipynb_checkpoints/` do repositório (`git rm -r src/.ipynb_checkpoints`).
- [x] Deixar de rastrear `src/__pycache__/` (`git rm --cached -r src/__pycache__`).

### P1 — Higiene rápida de código (~15 min, risco muito baixo)
- [x] Remover imports não usados: `Path` (`src/preprocessing.py`), `FAMILY_COLORS` (`src/analysis.py`).
- [x] Remover constantes/variáveis/parâmetros mortos: `PALETTE["reference"]` (`src/plots.py`), `best_fold_means` e `cv_selection_*` (`src/tuning.py`), `dark` e variáveis não usadas em `load_facts()` (`src/generate_presentation.py`), `ORANGE_LIGHT` e `label_left := ...; del label_left` (`src/generate_final_presentation.py`).
- [x] Separar/documentar as 8 chaves de auditoria em `EXPECTED_FACTS` (`src/generate_final_presentation.py`).
- [x] Adicionar comentários de intenção em `src/tuning.py` (L341) e `src/models.py` (L308 vs. L316).

### P2 — Refatoração estrutural (opcional / pós-entrega)
- [ ] Extrair `build_estimator(...)` em `src/models.py` e reutilizar em `build_gbr_pipeline`, `build_model_pipeline` e `src/analysis.py`.
- [ ] Extrair *helpers* comuns em `src/plots.py` (`_render_prediction_intervals`, `_annotate_bars`, `save_figure`) e tornar `configure_plot_style` pública.
- [ ] Centralizar `assert_no_nan_or_inf` e `load_split_indices`.
- [ ] Extrair `pptx_utils.py` e considerar mover os geradores de apresentações para fora do núcleo científico de `src/`.
- [ ] Remover efeitos secundários de `.mkdir()` / `matplotlib.use("Agg")` no `import` e adicionar avisos nos `except Exception:` de `src/data.py`.
