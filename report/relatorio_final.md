# Comparação de Perdas de Regressão Quantílica e Erro Quadrático Médio em Dados Tabulares

**Unidade Curricular:** Aprendizagem Computacional (APC) — 1.º ano de MEEC (2026/27)  
**Equipa:** António Fernandes (202305582) · José Marinho (202304867) · Santiago Marques (202304598)  
**Repositório:** `Quantile_Regression_Losses_APC`  
**Ambiente Experimental:** Python 3.13 · scikit-learn 1.9.1  

---

## Resumo Executivo

Este relatório apresenta uma comparação sistemática entre a regressão da média condicional — obtida pela minimização do erro quadrático médio (*Mean Squared Error*, MSE / `squared_error`) — e a regressão quantílica — obtida pela minimização da *Pinball Loss* para $\tau \in \{0{,}1,\, 0{,}5,\, 0{,}9\}$ — em três conjuntos de dados tabulares contínuos com escalas e regimes estatísticos distintos: *Concrete Compressive Strength* ($n = 1\,030$, `MPa`), *Energy Efficiency* — *Heating Load* ($n = 768$, `kWh/m²`) e *California Housing* ($n = 20\,640$, `` `$100k` ``). Partindo de um modelo de referência (*baseline*) `GradientBoostingRegressor` sem afinação, o estudo estende a análise a quatro famílias de modelos afinadas por validação cruzada `KFold` (5 folds, apenas no treino, perda nativa): regressão linear (`Ridge` vs. `QuantileRegressor`), `GradientBoostingRegressor` (`GBR`), `HistGradientBoostingRegressor` (`HistGBR`) e *Random Forest / Quantile Regression Forests* (`RF/QRF`, Meinshausen, 2006). Os resultados demonstram que a regressão quantílica reduz de forma consistente a *Pinball Loss* nas caudas (13,57% a 65,98% em $\tau = 0{,}1$; 36,73% a 70,35% em $\tau = 0{,}9$) e produz intervalos adaptativos, enquanto o MSE mantém menor RMSE na maioria dos casos (10/12). Adicionalmente, os diagnósticos *post-hoc* expõem fenómenos decisivos na prática: sub-cobertura e cruzamento de quantis no *boosting* afinado, degradação severa nas observações censuradas de *California Housing*, robustez local da mediana perante conflitos de rótulo em *Concrete Strength* e invariância efetiva dos modelos de árvores ao `StandardScaler`.

---

## Índice

1. [Introdução](#1-introdução)
2. [Fundamentação Teórica](#2-fundamentação-teórica)
3. [Conjuntos de Dados e Limitações](#3-conjuntos-de-dados-e-limitações)
4. [Metodologia](#4-metodologia)
5. [Resultados](#5-resultados)
6. [Discussão](#6-discussão)
7. [Conclusão](#7-conclusão)
8. [Referências](#8-referências)

---

## 1. Introdução

### 1.1. Contexto e Motivação

Na aprendizagem supervisionada para problemas de regressão, a formulação clássica procura estimar a média condicional $\mathbb{E}[Y \mid X = x]$ através da minimização do erro quadrático médio (MSE). Embora computacionalmente conveniente e ótimo sob hipóteses de erros gaussianos e homoscedásticos, este paradigma apresenta duas limitações estruturais em aplicações reais. Em primeiro lugar, a penalização quadrática atribui peso desproporcionado a resíduos de elevada magnitude, tornando o estimador sensível a observações extremas (*outliers*) ou ruidosas. Em segundo lugar, uma única previsão pontual omite informação sobre a forma, a assimetria e a dispersão local da distribuição condicional $Y \mid X = x$, impedindo distinguir previsões de elevada confiança de previsões sujeitas a forte incerteza (heteroscedasticidade).

A regressão quantílica responde diretamente a estas limitações ao substituir o MSE por uma função de perda assimétrica — a *Pinball Loss* — parametrizada por um nível de quantil $\tau \in (0, 1)$. Estimar simultaneamente os quantis condicionais de ordem 0,1, 0,5 e 0,9 ($P_{10}$, $P_{50}$ e $P_{90}$) permite obter uma alternativa robusta à média para a tendência central (a mediana condicional, $\tau = 0{,}5$) e construir intervalos de previsão centrais de 80%, $[\hat{q}_{0,1}(x),\, \hat{q}_{0,9}(x)]$, cuja largura se adapta localmente às variáveis explicativas.

### 1.2. Pergunta de Investigação

A investigação desenvolvida orienta-se pela seguinte pergunta central:

> *Em que condições a regressão quantílica oferece vantagens relativamente à minimização tradicional do erro quadrático médio (MSE), tanto na precisão pontual (mediana vs. média) como na quantificação da incerteza preditiva?*

Para responder de modo rigoroso, o estudo confronta ambos os paradigmas segundo critérios complementares: precisão pontual (RMSE e MAE), calibração marginal e perda própria de cada quantil (*Pinball Loss*), qualidade dos intervalos de previsão (cobertura PICP face ao nível nominal de 80% e largura média MPIW) e consistência estrutural (cruzamento de quantis).

### 1.3. Âmbito e Evolução Experimental

Na proposta inicial do projeto, o protocolo principal centrava-se na comparação do `GradientBoostingRegressor` (`squared_error` vs. `quantile` para $\alpha \in \{0{,}1,\, 0{,}5,\, 0{,}9\}$) nos três conjuntos de dados de referência. Ao longo da execução, manteve-se esse *baseline* original como ponto de comparação (`src/experiments.py`), mas alargou-se o estudo a um *benchmark* afinado por validação cruzada (`src/tuning.py`) envolvendo **quatro famílias de modelos** conceptualmente distintas:

1. **Família linear (`linear`):** `Ridge` (MSE) vs. `QuantileRegressor` com `solver="highs"` (programação linear exata).
2. **`GradientBoostingRegressor` (`gbr`):** *boosting* sequencial tradicional com otimização direta da perda MSE ou *quantile*.
3. **`HistGradientBoostingRegressor` (`hgb`):** *boosting* baseado em histogramas, mais rápido e escalável em conjuntos maiores.
4. **Florestas aleatórias / *Quantile Regression Forests* (`qrf`):** `RandomForestRegressor` (MSE) vs. implementação própria de `QuantileRandomForestRegressor` (Meinshausen, 2006) com matriz esparsa CSR.

Este alargamento foi complementado por um módulo de diagnósticos *post-hoc* (`src/analysis.py`) dedicado à calibração separada das caudas, ao impacto da censura superior em *California Housing*, à auditoria de duplicados em *Concrete Strength* e à ablação do `StandardScaler` nas famílias baseadas em árvores.

---

## 2. Fundamentação Teórica

A escolha da função de perda determina diretamente o funcional estatístico da distribuição condicional $F_{Y \mid X}(y \mid x)$ que o modelo procura estimar.

### 2.1. Média Condicional e Erro Quadrático Médio (MSE)

Na regressão tradicional por mínimos quadrados, a função de perda quadrática é definida por:

$$
L(y, \hat{y}) = (y - \hat{y})^2
$$

Para um vetor de entrada fixo $X = x$, a previsão pontual ótima $\hat{y}^*$ minimiza a perda esperada condicional:

$$
\hat{y}^* = \arg\min_{\hat{y} \in \mathbb{R}} \mathbb{E}\left[(Y - \hat{y})^2 \mid X = x\right]
$$

Derivando em ordem a $\hat{y}$ e igualando a zero (assumindo existência de segundo momento finito e permuta da derivada com o operador esperança), obtém-se:

$$
\frac{\partial}{\partial \hat{y}}\mathbb{E}\left[(Y - \hat{y})^2 \mid X = x\right] = -2\left(\mathbb{E}[Y \mid X = x] - \hat{y}\right) = 0 \implies \boxed{\hat{y}^* = \mathbb{E}[Y \mid X = x]}
$$

A penalização quadrática é **simétrica** — desvios positivos e negativos de igual magnitude sofrem o mesmo custo — e cresce quadraticamente com o erro (por exemplo, um erro de 10 contribui com 100 para o custo, enquanto um erro de 2 contribui apenas com 4). Por essa razão, minimizando o MSE estima-se a **média condicional**, uma estatística sensível a valores extremos e a caudas pesadas.

### 2.2. Quantis Condicionais e *Pinball Loss*

Na regressão quantílica, substitui-se o erro quadrático pela *Pinball Loss* (também designada *check loss*), parametrizada pelo nível de quantil $\tau \in (0, 1)$:

$$
L_\tau(y, \hat{y}) = \max\big(\tau(y - \hat{y}),\, (\tau - 1)(y - \hat{y})\big) =
\begin{cases}
\tau(y - \hat{y}), & y \ge \hat{y}, \\
(1 - \tau)(\hat{y} - y), & y < \hat{y}.
\end{cases}
$$

A expressão equivalente com função indicadora é $L_\tau(y, \hat{y}) = (y - \hat{y})\left(\tau - \mathbb{1}_{\{y < \hat{y}\}}\right)$. Pretende-se minimizar a perda esperada condicional:

$$
\hat{y}^* = \arg\min_{\hat{y} \in \mathbb{R}} \mathbb{E}\left[L_\tau(Y, \hat{y}) \mid X = x\right]
$$

Separando o integral nas regiões $y < \hat{y}$ e $y \ge \hat{y}$ e assumindo uma função de distribuição acumulada (FDA) condicional contínua $F_{Y \mid X}(\cdot \mid x)$, a condição de primeira ordem conduz a:

$$
\frac{\partial}{\partial \hat{y}}\mathbb{E}\left[L_\tau(Y, \hat{y}) \mid X = x\right] = (1 - \tau)\int_{-\infty}^{\hat{y}} f_{Y\mid X}(y\mid x)\,dy - \tau\int_{\hat{y}}^{+\infty} f_{Y\mid X}(y\mid x)\,dy = F_{Y \mid X}(\hat{y} \mid x) - \tau = 0
$$

Logo:

$$
F_{Y \mid X}(\hat{y}^* \mid x) = \tau \implies \boxed{\hat{y}^* = Q_\tau(Y \mid X = x)}
$$

A propriedade central da *Pinball Loss* é a sua **assimetria** controlada por $\tau$:

- **$\tau = 0{,}1$ (percentil 10):** sobrestimar o valor real ($y < \hat{y}$) custa $0{,}9$ por unidade de erro, enquanto subestimar ($y \ge \hat{y}$) custa apenas $0{,}1$ (razão 9:1). O ótimo desloca-se para o limite inferior abaixo do qual recai aproximadamente 10% da massa condicional.
- **$\tau = 0{,}5$ (mediana condicional):** ambas as direções têm peso $0{,}5$, resultando em $L_{0,5}(y, \hat{y}) = 0{,}5\,|y - \hat{y}|$. Minimizar $L_{0,5}$ equivale, a menos de um fator constante, a minimizar o erro absoluto médio (MAE / *Least Absolute Deviations*), conduzindo à **mediana condicional**.
- **$\tau = 0{,}9$ (percentil 90):** subestimar ($y \ge \hat{y}$) custa $0{,}9$ por unidade e sobrestimar ($y < \hat{y}$) custa $0{,}1$ (razão 9:1), empurrando a previsão para o percentil superior de 90%.

Ao combinar os estimadores de $\tau = 0{,}1$ e $\tau = 0{,}9$, obtém-se um **intervalo de previsão central de 80%**:

$$
I_{80\%}(x) = \left[\hat{q}_{0,1}(x),\, \hat{q}_{0,9}(x)\right]
$$

### 2.3. Regressão Quantílica Linear — Koenker e Bassett (1978)

No artigo fundador *Regression Quantiles* (*Econometrica*, 46(1), 33–50), Koenker e Bassett (1978) mostraram que os quantis amostrais — tradicionalmente definidos por ordenação — podem ser formulados como a solução de um problema de otimização com a perda assimétrica $\rho_\tau(u) = u(\tau - \mathbb{1}_{\{u < 0\}})$, generalizando o princípio para o modelo linear condicional:

$$
Q_Y(\tau \mid X = x) = x^\top \beta(\tau), \qquad \boxed{\hat{\beta}(\tau) = \arg\min_{\beta} \sum_{i=1}^{n} \rho_\tau\!\left(y_i - x_i^\top \beta\right)}
$$

Ao contrário da regressão linear clássica (OLS), em que existe um único vetor de coeficientes $\hat{\beta}_{\text{OLS}}$ para a média, cada quantil $\tau$ admite o seu próprio vetor $\hat{\beta}(\tau)$, permitindo captar efeitos heterogéneos das covariáveis em diferentes regiões da distribuição (incluindo heteroscedasticidade linear). A Tabela seguinte sintetiza o enquadramento unificado dos três estimadores clássicos:

| Método | Função de perda | Grandeza estimada | Formulação de otimização |
|---|---|---|---|
| Mínimos quadrados (OLS) | $(y - \hat{y})^2$ | Média condicional $\mathbb{E}[Y \mid X]$ | Solução fechada / linear |
| Mínimos desvios absolutos (LAD) | $|y - \hat{y}|$ | Mediana condicional $Q_{0,5}(Y \mid X)$ | Programação linear ($\tau = 0{,}5$) |
| Regressão quantílica | $\rho_\tau(y - \hat{y})$ | Quantil condicional $Q_\tau(Y \mid X)$ | Programação linear ($\tau \in (0, 1)$) |

Koenker e Bassett (1978) demonstram quatro propriedades fundamentais: (i) **robustez** a valores extremos (por evitar a elevação ao quadrado dos resíduos); (ii) **equivariância** a transformações lineares e mudanças de escala; (iii) **consistência e normalidade assintótica** sob condições regulares; e (iv) **eficiência estatística**, com desempenho competitivo face a OLS sob erros gaussianos e potencialmente superior para distribuições não gaussianas ou de caudas pesadas. Os autores salientam, contudo, que a regressão quantílica não é universalmente superior à regressão da média, constituindo uma alternativa complementar. Computacionalmente, por ser linear por partes, a minimização admite uma formulação exata como **problema de programação linear** (separando resíduos positivos e negativos) — mecanismo explorado neste projeto através do `QuantileRegressor(solver="highs")`.

### 2.4. *Quantile Regression Forests* — Meinshausen (2006) vs. *Gradient Boosting* Quantílico

No artigo *Quantile Regression Forests* (*JMLR*, 7, 983–999), Meinshausen (2006) generaliza as florestas aleatórias de Breiman (2001) para a estimação não paramétrica de toda a distribuição condicional $F(y \mid X = x)$, sem minimizar a *Pinball Loss* em modelos separados. Dado um conjunto de treino $\{(X_i, Y_i)\}_{i=1}^{n}$ e uma floresta de $k$ árvores parametrizadas por $\theta_1, \ldots, \theta_k$, seja $R_{\ell(x, \theta_t)}$ a folha em que um ponto $x$ recai na árvore $t$. O peso atribuído a cada observação de treino $i$ é:

$$
w_i(x, \theta_t) = \frac{\mathbb{1}_{\{X_i \in R_{\ell(x, \theta_t)}\}}}{\#\left\{j : X_j \in R_{\ell(x, \theta_t)}\right\}}, \qquad w_i(x) = \frac{1}{k}\sum_{t=1}^{k} w_i(x, \theta_t)
$$

Enquanto uma *Random Forest* clássica retém apenas a média ponderada $\hat{\mu}(x) = \sum_{i=1}^{n} w_i(x) Y_i$, a *Quantile Regression Forest* (QRF) preserva todas as observações nas folhas e reconstrói a FDA condicional empírica ponderada:

$$
\boxed{\hat{F}(y \mid X = x) = \sum_{i=1}^{n} w_i(x)\,\mathbb{1}_{\{Y_i \le y\}}}
$$

Qualquer quantil condicional $\tau \in (0, 1)$ é extraído por inversão generalizada:

$$
\boxed{\hat{Q}_\tau(x) = \inf\left\{y \in \mathbb{R} : \hat{F}(y \mid X = x) \ge \tau\right\}}
$$

É essencial **não confundir** a QRF com o *Gradient Boosting* quantílico (`GBR` / `HistGBR`):

| Dimensão | *Gradient Boosting* Quantílico (`GBR` / `HistGBR`) | *Quantile Regression Forests* (`QRF`, Meinshausen 2006) |
|---|---|---|
| Critério de otimização | Minimização direta da *Pinball Loss* em cada iteração | Divisões guiadas por variância (MSE); quantis extraídos *a posteriori* da FDA |
| Número de modelos treinados | 3 modelos independentes (um por $\tau$) | **1 única floresta** para todos os quantis $\tau$ |
| Cruzamento de quantis | Possível (ex.: $\hat{q}_{0,1} > \hat{q}_{0,5}$ ou $\hat{q}_{0,5} > \hat{q}_{0,9}$) | **0,00% estrutural** (FDA não decrescente partilhada) |
| Extrapolação fora do treino | Possível de forma limitada (soma aditiva de resíduos) | Não extrapola (suporte restrito aos $Y_i$ de treino) |
| Custo e memória | Baixo a moderado (dependendo de `n_estimators` e histogramas) | Maior na inferência; mitigado no projeto via matriz esparsa CSR |

Sob condições de regularidade (fração mínima nas folhas, contração do diâmetro das folhas com $n$ e continuidade/monotonicidade da FDA), Meinshausen (2006) demonstra consistência uniforme de $\hat{F}(y \mid X = x)$ e, por conseguinte, consistência de $\hat{Q}_\tau(x)$. Contudo, o facto de as divisões otimizarem a variância e não a *Pinball Loss* pode revelar-se subótimo em regiões onde subpopulações partilham a mesma média mas exibem dispersões distintas.

---

## 3. Conjuntos de Dados e Limitações

### 3.1. Descrição dos Conjuntos de Dados

Foram selecionados três conjuntos de dados tabulares clássicos, todos com **8 variáveis explicativas contínuas ou numéricas** e **zero valores omissos**, mas abrangendo três ordens de grandeza amostral e fenómenos estruturais distintos:

1. **Concrete Compressive Strength (UCI ID 165; Yeh, 1998):** 1 030 amostras de ensaios laboratoriais de betão. As 8 *features* representam os componentes da mistura — `Cement`, `Blast Furnace Slag`, `Fly Ash`, `Water`, `Superplasticizer`, `Coarse Aggregate` e `Fine Aggregate` (em kg/m³) — e o tempo de cura `Age` (em dias). A variável-alvo é `Concrete_compressive_strength` (resistência à compressão do betão, em `MPa`). Avalia relações não lineares em regime amostral pequeno/médio.
2. **Energy Efficiency (UCI ID 242; Tsanas & Xifara, 2012):** 768 simulações térmicas de edifícios residenciais. As 8 *features* são `X1` (compacidade relativa), `X2` (área superficial), `X3` (área de paredes), `X4` (área de cobertura), `X5` (altura total), `X6` (orientação), `X7` (área envidraçada) e `X8` (distribuição da área envidraçada). Conforme definido na proposta, selecionou-se exclusivamente `Y1` (*Heating Load*, em `kWh/m²`) como variável-alvo, excluindo-se `Y2` (*Cooling Load*) para evitar fuga de informação e manter o foco univariado. Avalia estabilidade e variabilidade do erro em regime amostral reduzido.
3. **California Housing (scikit-learn; Pace & Barry, 1997):** 20 640 grupos de blocos censitários da Califórnia (censo de 1990). As 8 *features* incluem `MedInc` (rendimento mediano), `HouseAge` (idade mediana das habitações), `AveRooms` (média de divisões), `AveBedrms` (média de quartos), `Population` (população), `AveOccup` (ocupação média), `Latitude` e `Longitude`. A variável-alvo é `MedHouseVal` (valor mediano das habitações, em centenas de milhares de dólares, `` `$100k` ``). Avalia o comportamento em maior escala, heteroscedasticidade espacial e **censura no limite superior**.

A Tabela 1 apresenta o resumo descritivo exato extraído de `results/metrics/dataset_summary.csv`.

**Tabela 1 — Resumo estatístico e de qualidade dos conjuntos de dados (`dataset_summary.csv`).**

| Conjunto de dados | Alvo (unidade) | Amostras | Features | Omissos | Linhas duplicadas | Mín. | $Q_{0,10}$ | $Q_{0,25}$ | Mediana | Média | Desvio-padrão | $Q_{0,75}$ | $Q_{0,90}$ | Máx. | Assimetria |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Concrete Strength* | `Concrete_compressive_strength` (`MPa`) | 1 030 | 8 | 0 | 25 | 2,33 | 14,20 | 23,71 | 34,45 | 35,82 | 16,71 | 46,14 | 58,82 | 82,60 | +0,42 |
| *Energy Efficiency* | `Y1` (`kWh/m²`) | 768 | 8 | 0 | 0 | 6,01 | 11,22 | 12,99 | 18,95 | 22,31 | 10,09 | 31,67 | 36,70 | 43,10 | +0,36 |
| *California Housing* | `MedHouseVal` (`` `$100k` ``) | 20 640 | 8 | 0 | 0 | 0,15 | 0,82 | 1,20 | 1,80 | 2,07 | 1,15 | 2,65 | 3,77 | 5,00 | +0,98 |

### 3.2. Distribuição das Variáveis-Alvo

A inspeção visual das distribuições marginais (Figura 1) revela perfis marcadamente distintos que condicionam diretamente o comportamento dos estimadores de média e de quantis.

![Distribuição das variáveis-alvo nos três conjuntos de dados](../results/figures/target_distributions.png)

*Figura 1 — Histogramas e estimativas de densidade (KDE) das variáveis-alvo dos três conjuntos de dados, assinalando média, mediana e o limite superior de censura (`5.0`) em California Housing. Fonte: `results/figures/target_distributions.png`.*

Observam-se três padrões estruturais claros:

- ***Concrete Strength*:** distribuição unimodal e relativamente dispersa (desvio-padrão de 16,71 `MPa`, amplitude de 2,33 a 82,60 `MPa`), com assimetria positiva moderada (+0,42; média de 35,82 vs. mediana de 34,45 `MPa`).
- ***Energy Efficiency*:** distribuição claramente **bimodal**, com uma concentração acentuada em torno de 11–16 `kWh/m²` e um segundo modo em torno de 26–36 `kWh/m²`, o que explica a distância acentuada entre média (22,31 `kWh/m²`) e mediana (18,95 `kWh/m²`) apesar da assimetria global moderada (+0,36).
- ***California Housing*:** distribuição fortemente assimétrica à direita (+0,98; média de 2,07 vs. mediana de 1,80 `` `$100k` ``), exibindo um **pico artificial abrupto no limite superior `5.0`** resultante da censura aplicada no registo censitário original.

### 3.3. Limitações Estruturais e Incompatibilidade de Escalas

Antes da modelação, identificam-se três limitações que condicionam a interpretação dos resultados:

1. **Censura à direita em *California Housing*:** no conjunto completo, **992 observações (4,81%)** verificam `MedHouseVal >= 5.0`, das quais **965** assumem exatamente o teto `5.00001`. No conjunto de teste ($n = 4\,128$), **184 observações (4,46%)** encontram-se censuradas (`179` com valor `5.00001` e `5` com valor `5.0`). Como o verdadeiro valor monetário acima do teto não é observado, a estimação do quantil superior $\hat{q}_{0,9}$ e a avaliação da cobertura nesse extremo ficam diretamente comprometidas.
2. **Duplicados e conflitos de rótulo em *Concrete Strength*:** existem **25 linhas duplicadas exatas em excesso**, distribuídas por 11 grupos que somam 36 linhas. Adicionalmente, agrupando apenas pelas 8 *features*, identificam-se 19 grupos repetidos (57 linhas), dos quais **9 grupos apresentam valores distintos da variável-alvo** — refletindo variabilidade experimental ou variáveis omitidas no ensaio de betão. Estes registos são auditados quantitativamente na Secção 6.4.
3. **Incompatibilidade de escalas:** as métricas de erro absoluto (`RMSE`, `MAE`, *Pinball Loss* e `MPIW`) são expressas nas unidades nativas de cada problema (`MPa`, `kWh/m²` e `` `$100k` ``). Por conseguinte, magnitudes absolutas não devem ser comparadas diretamente entre conjuntos de dados distintos; comparações inter-dataset devem restringir-se a métricas adimensionais (PICP, desvios em pontos percentuais, taxa de cruzamento e variações relativas).

---

## 4. Metodologia

### 4.1. Divisão Treino/Teste e Pré-processamento sem Fuga de Dados

Para cada conjunto de dados, aplicou-se uma divisão fixa **80% treino / 20% teste** (`train_test_split` com `shuffle=True`, `random_state=42`, implementado em `src/preprocessing.py`). Os índices exatos de cada partição foram persistidos em `data/processed/*_split_indices.json` e reutilizados sem alteração por todas as experiências, garantindo avaliação estritamente sobre as mesmas observações de teste:

- *Concrete Strength:* **824** treino / **206** teste.
- *Energy Efficiency:* **614** treino / **154** teste.
- *California Housing:* **16 512** treino / **4 128** teste.

O conjunto de teste nunca foi utilizado na seleção de hiperparâmetros, no pré-processamento nem na escolha de modelos. Seguindo a proposta inicial, todas as pipelines encapsulam um `StandardScaler` seguido do regressor através de `sklearn.pipeline.Pipeline`, garantindo que média e desvio-padrão são ajustados **exclusivamente** aos dados de treino (e dentro de cada fold da validação cruzada), eliminando fuga de dados (*data leakage*). Embora os métodos baseados em árvores sejam teoricamente invariantes a transformações monótonas de escala, o escalonamento foi mantido no protocolo principal por uniformidade com a família `linear` e com a proposta; uma ablação complementar sem `StandardScaler` nas árvores é reportada na Secção 6.5.

### 4.2. Famílias de Modelos Avaliadas

As quatro famílias encontram-se implementadas em `src/models.py`:

- **Referência (*Baseline*, `src/experiments.py`):** `GradientBoostingRegressor` com os hiperparâmetros por omissão (`n_estimators=100`, `learning_rate=0.1`, `max_depth=3`, `min_samples_split=2`, `min_samples_leaf=1`, `subsample=1.0`, `random_state=42`), comparando `loss="squared_error"` com `loss="quantile"` em $\alpha \in \{0{,}1,\, 0{,}5,\, 0{,}9\}$.
- **`linear`:** `Ridge(random_state=42)` para a média condicional (MSE) vs. `QuantileRegressor(quantile=alpha, solver="highs")` para os três quantis, resolvido por programação linear exata com o otimizador HiGHS.
- **`gbr`:** `GradientBoostingRegressor` (`squared_error` vs. `quantile`), com `subsample=1.0` e `random_state=42`.
- **`hgb`:** `HistGradientBoostingRegressor` (`squared_error` vs. `quantile`, `early_stopping=False`, `random_state=42`), garantindo que todas as iterações `max_iter` são comparáveis sem paragem antecipada aleatória.
- **`qrf`:** `RandomForestRegressor(criterion="squared_error", n_estimators=200, random_state=42)` para MSE vs. classe própria **`QuantileRandomForestRegressor`** (`n_estimators=200`, `random_state=42`), fiel a Meinshausen (2006). Para escalar eficientemente até *California Housing* sem construir matrizes densas $n_{\text{test}} \times n_{\text{train}}$, a implementação: (1) ordena as observações de treino por ordem crescente de `y` com `mergesort` antes do ajuste da floresta; (2) armazena os pesos de cada folha numa matriz esparsa `scipy.sparse.csr_matrix` com entradas $1 / (k \cdot \#\{\text{amostras na folha}\})$ e um vetor de mapeamento por árvore (`_leaf_lookup_`); e (3) executa inferência simultânea dos três quantis em blocos (`chunk_size=256`), acumulando a FDA via `np.cumsum` e invertendo-a com `np.searchsorted(..., side="left")`.

### 4.3. Validação Cruzada e Afinação de Hiperparâmetros

A afinação (`src/tuning.py`) foi efetuada exclusivamente sobre o conjunto de treino mediante validação cruzada **`KFold(n_splits=5, shuffle=True, random_state=42)`**, com critério de seleção alinhado à **perda nativa** de cada variante:

- Variantes **`squared_error`**: seleção por `neg_root_mean_squared_error` (minimização de RMSE).
- Variantes **`quantile`** (`linear`, `gbr`, `hgb`): seleção independente por `mean_pinball_loss(alpha=tau)` (minimização da *Pinball Loss* do respetivo quantil).
- Variante **`qrf` quantílica** (`_tune_qrf_quantiles`): uma única floresta é ajustada por fold e combinação de hiperparâmetros, prevendo em simultâneo $\tau \in \{0{,}1,\, 0{,}5,\, 0{,}9\}$; os melhores hiperparâmetros são escolhidos minimizando a **média das três *Pinball Losses*** em validação cruzada.

A Tabela 2 documenta o espaço de pesquisa (`get_param_grid` em `src/models.py`). O tempo total acumulado de afinação nos três conjuntos de dados e quatro famílias foi de **723,29 s (12,05 min)** (`sum total_fit_time_s` em `tuned_metrics.csv`).

**Tabela 2 — Espaço de pesquisa de hiperparâmetros para validação cruzada (`KFold`, 5 folds).**

| Família | Variante | Grelha de hiperparâmetros | Combinações |
|---|---|---|---:|
| `linear` | MSE (`Ridge`) | `alpha` $\in \{0{,}0;\; 10^{-3};\; 10^{-2};\; 10^{-1};\; 1{,}0;\; 10{,}0\}$ | 6 |
| `linear` | Quantil (`QuantileRegressor`) | `alpha` $\in \{0{,}0;\; 10^{-4};\; 10^{-3};\; 10^{-2};\; 10^{-1}\}$ | 5 |
| `gbr` | MSE e Quantil | `n_estimators` $\in \{100, 250\}$; `learning_rate` $\in \{0{,}05, 0{,}1\}$; `max_depth` $\in \{3, 5\}$; `min_samples_leaf` $\in \{1, 5, 15\}$ | 24 |
| `hgb` | MSE e Quantil | `max_iter` $\in \{100, 250\}$; `learning_rate` $\in \{0{,}05, 0{,}1\}$; `max_leaf_nodes` $\in \{15, 31\}$; `min_samples_leaf` $\in \{5, 15, 30\}$ | 24 |
| `qrf` | MSE e Quantil (`n_estimators=200`) | `max_depth` $\in \{\text{None}, 10, 20\}$; `min_samples_leaf` $\in \{1, 3, 10\}$; `max_features` $\in \{1{,}0;\; 0{,}6\}$ | 18 |

A Tabela 3 regista os hiperparâmetros selecionados pela validação cruzada e o tempo total de afinação registado por família e dataset (`tuned_metrics.csv` / `cv_results.csv`).

**Tabela 3 — Melhores hiperparâmetros selecionados em CV (5 folds, perda nativa) e tempo total de afinação.**

| Dataset | Família | MSE (`squared_error`) | $\tau = 0{,}1$ | $\tau = 0{,}5$ | $\tau = 0{,}9$ | Tempo (s) |
|---|---|---|---|---|---|---:|
| *Concrete* | `linear` | `alpha=0.1` | `alpha=0.0` | `alpha=0.0` | `alpha=0.0001` | 3,83 |
| *Concrete* | `gbr` | `lr=0.1, d=5, leaf=15, n=250` | `lr=0.1, d=5, leaf=15, n=250` | `lr=0.1, d=5, leaf=15, n=250` | `lr=0.1, d=3, leaf=15, n=250` | 20,13 |
| *Concrete* | `hgb` | `lr=0.1, iter=250, nodes=15, leaf=5` | `lr=0.1, iter=250, nodes=15, leaf=30` | `lr=0.1, iter=250, nodes=31, leaf=5` | `lr=0.05, iter=250, nodes=15, leaf=30` | 14,12 |
| *Concrete* | `qrf` | `d=20, feat=1.0, leaf=1` | `d=None, feat=0.6, leaf=1` | `d=None, feat=0.6, leaf=1` | `d=None, feat=0.6, leaf=1` | 26,24 |
| *Energy* | `linear` | `alpha=0.01` | `alpha=0.001` | `alpha=0.0001` | `alpha=0.0` | 0,45 |
| *Energy* | `gbr` | `lr=0.1, d=5, leaf=1, n=250` | `lr=0.1, d=3, leaf=1, n=250` | `lr=0.1, d=5, leaf=1, n=250` | `lr=0.1, d=5, leaf=15, n=250` | 15,18 |
| *Energy* | `hgb` | `lr=0.1, iter=250, nodes=15, leaf=5` | `lr=0.1, iter=250, nodes=15, leaf=5` | `lr=0.1, iter=250, nodes=15, leaf=5` | `lr=0.1, iter=250, nodes=15, leaf=15` | 11,09 |
| *Energy* | `qrf` | `d=10, feat=0.6, leaf=1` | `d=10, feat=1.0, leaf=1` | `d=10, feat=1.0, leaf=1` | `d=10, feat=1.0, leaf=1` | 22,91 |
| *California* | `linear` | `alpha=1.0` | `alpha=0.0` | `alpha=0.0001` | `alpha=0.0001` | 87,27 |
| *California* | `gbr` | `lr=0.1, d=5, leaf=15, n=250` | `lr=0.1, d=5, leaf=15, n=250` | `lr=0.1, d=5, leaf=15, n=250` | `lr=0.1, d=5, leaf=15, n=250` | 298,79 |
| *California* | `hgb` | `lr=0.1, iter=250, nodes=31, leaf=30` | `lr=0.1, iter=250, nodes=31, leaf=30` | `lr=0.1, iter=250, nodes=31, leaf=30` | `lr=0.1, iter=250, nodes=31, leaf=30` | 31,07 |
| *California* | `qrf` | `d=None, feat=0.6, leaf=1` | `d=20, feat=0.6, leaf=1` | `d=20, feat=0.6, leaf=1` | `d=20, feat=0.6, leaf=1` | 192,22 |

*Nota sobre abreviaturas: `lr` = `learning_rate`; `d` = `max_depth`; `leaf` = `min_samples_leaf`; `n` = `n_estimators`; `iter` = `max_iter`; `nodes` = `max_leaf_nodes`; `feat` = `max_features`. No `qrf`, os três quantis partilham obrigatoriamente os mesmos hiperparâmetros porque derivam de uma única floresta.*

Destaca-se que em quase todos os modelos de `gbr` e `hgb` a validação cruzada selecionou o número máximo de árvores/iterações da grelha (`250`), sinalizando que modelos mais expressivos foram preferidos pela perda de validação interna — um fator relevante na discussão de sobreajuste das caudas (Secção 6.1).

### 4.4. Métricas de Avaliação e Protocolo de Ordenação *Post-Hoc*

Todas as métricas principais são implementadas em `src/evaluation.py` e validadas sem valores `NaN` ou infinitos:

- **RMSE (*Root Mean Squared Error*, unidade do alvo):** penaliza mais fortemente erros elevados; métrica natural da média condicional:
  $$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$
- **MAE (*Mean Absolute Error*, unidade do alvo):** penalização linear; métrica natural da mediana condicional:
  $$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$
- ***Pinball Loss* (unidade do alvo):** avaliada no quantil próprio de cada modelo quantílico ($\tau \in \{0{,}1,\, 0{,}5,\, 0{,}9\}$) e, para referência cruzada, também nas previsões MSE (esclarecendo que o modelo MSE não foi treinado para $\tau \in \{0{,}1,\, 0{,}9\}$). Define-se ainda a média quantílica `mean_quantile_pinball` $= \frac{1}{3}\left(L_{0,1} + L_{0,5} + L_{0,9}\right)$.
- **PICP (*Prediction Interval Coverage Probability*, %):** proporção de observações de teste contidas no intervalo fechado $[\hat{q}_{0,1}(x_i),\, \hat{q}_{0,9}(x_i)]$, comparada ao alvo nominal de **80%**:
  $$\text{PICP} = \frac{100}{n}\sum_{i=1}^{n}\mathbb{1}\left[\hat{q}_{0,1}(x_i) \le y_i \le \hat{q}_{0,9}(x_i)\right]$$
- **MPIW (*Mean Prediction Interval Width*, unidade do alvo):** largura média dos intervalos, que deve ser interpretada sempre em conjunto com o PICP:
  $$\text{MPIW} = \frac{1}{n}\sum_{i=1}^{n}\left(\hat{q}_{0,9}(x_i) - \hat{q}_{0,1}(x_i)\right)$$
- **Calibração separada das caudas (%):** proporção empírica de observações abaixo ou igual a cada quantil previsto ($\mathbb{P}_{\text{emp}}(y \le \hat{q}_\tau)$, comparada aos nominais 10%, 50% e 90%). Na decomposição das falhas de cobertura, definem-se `lower_miss` ($y < \hat{q}_{0,1}$) e `upper_miss` ($y > \hat{q}_{0,9}$), satisfazendo exatamente $100 - \text{PICP} = \text{lower\_miss} + \text{upper\_miss} - \text{sobreposição}$ (em que a sobreposição ocorre quando $\hat{q}_{0,1} > \hat{q}_{0,9}$ e simultaneamente $y < \hat{q}_{0,1}$ e $y > \hat{q}_{0,9}$).
- **Cruzamento de quantis e ordenação *post-hoc*:** conta-se a fração de observações que violam $\hat{q}_{0,1} \le \hat{q}_{0,5} \le \hat{q}_{0,9}$ (qualquer uma das condições $\hat{q}_{0,1} > \hat{q}_{0,5}$, $\hat{q}_{0,5} > \hat{q}_{0,9}$ ou $\hat{q}_{0,1} > \hat{q}_{0,9}$). **Nenhuma previsão é corrigida silenciosamente:** todas as métricas principais são calculadas sobre as previsões **brutas**; adicionalmente, aplica-se a ordenação *post-hoc* por observação (`sort_quantile_predictions`, i.e., `np.sort([q10, q50, q90])`) para reportar lado a lado o efeito antes e depois da correção.

### 4.5. Ambiente e Reprodutibilidade

O *pipeline* modular encontra-se em `src/` (`data.py`, `preprocessing.py`, `evaluation.py`, `models.py`, `experiments.py`, `tuning.py`, `plots.py`, `analysis.py`), executável sobre Python 3.13 com `numpy>=2.5.0`, `pandas>=3.0.0`, `scikit-learn>=1.9.0` (1.9.1 utilizado), `scipy`, `matplotlib>=3.11.0`, `seaborn>=0.13.2` e `python-pptx>=1.0.2`. Todas as tabelas de métricas (12 CSVs em `results/metrics/`) e as 15 figuras a 300 DPI (`results/figures/`) são persistidas para permitir auditoria e regeneração integral sem necessidade de repetir a validação cruzada.

---

## 5. Resultados

### 5.1. Modelo de Referência (*Baseline* — GBR sem Afinação)

A Tabela 4 consolida os resultados do modelo de referência original (`GradientBoostingRegressor` com `n_estimators=100`, `max_depth=3`, `learning_rate=0.1`, `min_samples_leaf=1`), extraídos de `results/metrics/baseline_metrics.csv`.

**Tabela 4 — Desempenho do *baseline* `GradientBoostingRegressor` sem afinação (`baseline_metrics.csv`).**

| Dataset (unidade) | MSE RMSE | $q_{0,5}$ RMSE | MSE MAE | $q_{0,5}$ MAE | MSE $L_{0,1}$ | $q_{0,1}$ $L_{0,1}$ | MSE $L_{0,5}$ | $q_{0,5}$ $L_{0,5}$ | MSE $L_{0,9}$ | $q_{0,9}$ $L_{0,9}$ | Pinball Média | PICP (%) | MPIW | Cruz. (%) | Emp. $\le q_{0,1}$ | Emp. $\le q_{0,5}$ | Emp. $\le q_{0,9}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Concrete* (`MPa`) | 5,4951 | 5,5837 | 4,1387 | 4,1859 | 1,7828 | 1,0570 | 2,0694 | 2,0930 | 2,3560 | 1,1400 | 1,4300 | 67,48 | 14,10 | 6,80 | 13,59 | 47,09 | 81,07 |
| *Energy* (`kWh/m²`) | 0,5151 | 0,6559 | 0,3862 | 0,4254 | 0,1986 | 0,1955 | 0,1931 | 0,2127 | 0,1876 | 0,1216 | 0,1766 | 78,57 | 2,76 | 11,69 | 11,04 | 53,25 | 89,61 |
| *California* (`` `$100k` ``) | 0,5422 | 0,5871 | 0,3717 | 0,3851 | 0,1859 | 0,0768 | 0,1858 | 0,1926 | 0,1857 | 0,1123 | 0,1272 | 76,84 | 1,26 | 1,38 | 10,83 | 50,10 | 87,67 |

*Nota: no baseline, o cruzamento de quantis ocorreu apenas entre pares adjacentes (`q10>q90` = 0,00% nos três datasets): 14 amostras em Concrete (3,40% `q10>q50` e 3,40% `q50>q90`), 18 em Energy (5,84% e 5,84%) e 57 em California (0,56% e 0,82%).*

![Comparação de RMSE e MAE no baseline GBR sem afinação](../results/figures/point_errors_comparison.png)

*Figura 2 — Erros pontuais (RMSE e MAE) do baseline `GradientBoostingRegressor` sem afinação: MSE (média condicional) vs. $\tau = 0{,}5$ (mediana condicional). Fonte: `results/figures/point_errors_comparison.png`.*

![PICP e MPIW no baseline GBR sem afinação](../results/figures/picp_mpiw_comparison.png)

*Figura 3 — Cobertura (PICP face ao alvo de 80%) e largura média (MPIW em unidades nativas) do baseline `GradientBoostingRegressor` sem afinação. Fonte: `results/figures/picp_mpiw_comparison.png`.*

No *baseline*, o MSE supera o modelo $q_{0,5}$ em ambos os erros pontuais (RMSE e MAE) nos três conjuntos de dados. Em contrapartida, nas caudas ($\tau = 0{,}1$ e $0{,}9$), a otimização quantílica reduz a *Pinball Loss* em todos os casos, e atinge coberturas já relativamente próximas do nominal em *Energy* (78,57%) e *California* (76,84%), embora com sub-cobertura acentuada em *Concrete* (67,48%). Os gráficos individuais dos intervalos do *baseline* para 60 amostras de teste encontram-se preservados em `results/figures/prediction_intervals_concrete.png`, `prediction_intervals_energy.png` e `prediction_intervals_california.png`.

### 5.2. Precisão Pontual dos Modelos Afinados (MSE vs. Mediana $\tau = 0{,}5$)

A Tabela 5 compara os erros pontuais (`RMSE` e `MAE`) das quatro famílias afinadas no conjunto de teste, juntamente com o RMSE médio de validação cruzada (`cv_mse_rmse`), a partir de `results/metrics/tuned_metrics.csv`. Os melhores valores por conjunto de dados estão assinalados a **negrito**.

**Tabela 5 — Precisão pontual dos modelos afinados no conjunto de teste (`tuned_metrics.csv`).**

| Dataset (unidade) | Família | CV MSE RMSE | MSE RMSE | $q_{0,5}$ RMSE | MSE MAE | $q_{0,5}$ MAE | Melhor RMSE | Melhor MAE |
|---|---|---:|---:|---:|---:|---:|---|---|
| *Concrete* (`MPa`) | Linear (`Ridge` / `QR`) | 10,6270 | 9,7964 | 11,0474 | 7,7462 | 7,8586 | MSE | MSE |
| *Concrete* (`MPa`) | `GBR` | 4,7443 | 4,4867 | 4,7907 | 3,0815 | 3,3607 | MSE | MSE |
| *Concrete* (`MPa`) | **`HistGBR`** | **4,6336** | **4,4022** | **4,2412** | **2,8304** | **2,8166** | $q_{0,5}$ | $q_{0,5}$ |
| *Concrete* (`MPa`) | `RF` / `QRF` | 5,3013 | 5,5491 | 5,2926 | 3,8006 | 3,5446 | $q_{0,5}$ | $q_{0,5}$ |
| *Energy* (`kWh/m²`) | Linear (`Ridge` / `QR`) | 2,9158 | 3,0255 | 3,0896 | 2,1821 | 2,1217 | MSE | $q_{0,5}$ |
| *Energy* (`kWh/m²`) | `GBR` | **0,3725** | 0,4179 | 0,4270 | 0,2797 | 0,2903 | MSE | MSE |
| *Energy* (`kWh/m²`) | **`HistGBR`** | 0,3938 | **0,3526** | **0,3868** | **0,2583** | **0,2681** | MSE | MSE |
| *Energy* (`kWh/m²`) | `RF` / `QRF` | 0,5117 | 0,5119 | 0,5663 | 0,3732 | 0,3834 | MSE | MSE |
| *California* (`` `$100k` ``) | Linear (`Ridge` / `QR`) | 0,7205 | 0,7456 | 0,7636 | 0,5332 | 0,5120 | MSE | $q_{0,5}$ |
| *California* (`` `$100k` ``) | `GBR` | 0,4692 | 0,4599 | 0,5068 | 0,3060 | 0,3235 | MSE | MSE |
| *California* (`` `$100k` ``) | **`HistGBR`** | **0,4572** | **0,4379** | **0,4745** | **0,2882** | **0,2959** | MSE | MSE |
| *California* (`` `$100k` ``) | `RF` / `QRF` | 0,4989 | 0,4958 | 0,5016 | 0,3220 | 0,3048 | MSE | $q_{0,5}$ |

![Comparação de RMSE e MAE entre as 4 famílias afinadas](../results/figures/model_comparison_point_errors.png)

*Figura 4 — Comparação de RMSE e MAE no conjunto de teste entre MSE (média condicional) e $\tau = 0{,}5$ (mediana condicional) nas quatro famílias afinadas, com referência ao baseline `GBR` sem afinação (linha tracejada). Fonte: `results/figures/model_comparison_point_errors.png`.*

Os resultados quantitativos evidenciam quatro factos claros:

1. **Ganho expressivo da afinação:** comparando o `GBR` afinado com o *baseline* sem afinação, o `mse_rmse` desceu **1,0084 `MPa`** em *Concrete* (5,4951 → 4,4867), **0,0972 `kWh/m²`** em *Energy* (0,5151 → 0,4179) e **0,0823 `` `$100k` ``** em *California* (0,5422 → 0,4599). O mesmo padrão verificou-se em `q50_rmse` (−0,7930 `MPa`, −0,2289 `kWh/m²` e −0,0803 `` `$100k` ``) e `q50_mae` (−0,8252 `MPa`, −0,1351 `kWh/m²` e −0,0616 `` `$100k` ``).
2. **Domínio das famílias não lineares:** os modelos baseados em árvores superam amplamente a família `linear` nos três datasets — o caso mais extremo ocorre em *Energy*, onde o `HistGBR` reduz o `mse_rmse` em **88,35%** face ao `Ridge` (0,3526 vs. 3,0255 `kWh/m²`). Em todos os datasets, o **`HistGBR`** alcançou o melhor RMSE e o melhor MAE globais.
3. **MSE vs. mediana ($\tau = 0{,}5$) em RMSE:** como esperado pela teoria, o MSE obteve menor RMSE em **10 das 12** combinações. As duas exceções ocorreram ambas em *Concrete Strength*: `HistGBR` ($q_{0,5}$: 4,2412 vs. MSE: 4,4022 `MPa`) e `RF/QRF` ($q_{0,5}$: 5,2926 vs. MSE: 5,5491 `MPa`).
4. **MSE vs. mediana ($\tau = 0{,}5$) em MAE:** a mediana venceu em **5 das 12** combinações — `HistGBR` e `QRF` em *Concrete*, `Linear` em *Energy*, e `Linear` e `QRF` em *California* — demonstrando que mesmo para a métrica própria da mediana, o ganho não é universal (por exemplo, no *boosting* em *Energy* e *California*, o MSE manteve MAE ligeiramente inferior).

### 5.3. Desempenho Quantílico (*Pinball Loss*)

A Tabela 6 apresenta a *Pinball Loss* bruta (pré-ordenação) avaliada para cada modelo em $\tau \in \{0{,}1,\, 0{,}5,\, 0{,}9\}$, bem como a perda média quantílica (`tuned_metrics.csv`). Relembra-se que as previsões MSE são incluídas como referência cruzada, não tendo sido otimizadas para $\tau = 0{,}1$ nem $\tau = 0{,}9$.

**Tabela 6 — *Pinball Loss* bruta (pré-ordenação) nas quatro famílias afinadas (`tuned_metrics.csv`).**

| Dataset (unidade) | Família | MSE $L_{0,1}$ | $q_{0,1}$ $L_{0,1}$ | MSE $L_{0,5}$ | $q_{0,5}$ $L_{0,5}$ | MSE $L_{0,9}$ | $q_{0,9}$ $L_{0,9}$ | Pinball Média |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| *Concrete* (`MPa`) | Linear (`Ridge` / `QR`) | 3,8659 | 1,6384 | 3,8731 | 3,9293 | 3,8803 | 1,5456 | 2,3711 |
| *Concrete* (`MPa`) | `GBR` | 1,2635 | 0,8219 | 1,5407 | 1,6804 | 1,8180 | **0,9019** | 1,1347 |
| *Concrete* (`MPa`) | **`HistGBR`** | 1,1663 | 0,9281 | 1,4152 | **1,4083** | 1,6641 | 0,9750 | **1,1038** |
| *Concrete* (`MPa`) | `RF` / `QRF` | 1,5665 | **0,8159** | 1,9003 | 1,7723 | 2,2340 | 1,0408 | 1,2097 |
| *Energy* (`kWh/m²`) | Linear (`Ridge` / `QR`) | 0,9969 | 0,4474 | 1,0911 | 1,0608 | 1,1852 | 0,3514 | 0,6199 |
| *Energy* (`kWh/m²`) | **`GBR`** | 0,1280 | **0,0835** | 0,1399 | 0,1451 | 0,1517 | 0,0761 | **0,1016** |
| *Energy* (`kWh/m²`) | `HistGBR` | 0,1304 | 0,1127 | 0,1292 | **0,1341** | 0,1279 | 0,0755 | 0,1074 |
| *Energy* (`kWh/m²`) | `RF` / `QRF` | 0,1994 | 0,1015 | 0,1866 | 0,1917 | 0,1738 | **0,0692** | 0,1208 |
| *California* (`` `$100k` ``) | Linear (`Ridge` / `QR`) | 0,2652 | 0,0902 | 0,2666 | 0,2560 | 0,2680 | 0,1540 | 0,1667 |
| *California* (`` `$100k` ``) | `GBR` | 0,1552 | 0,0648 | 0,1530 | 0,1617 | 0,1507 | 0,0954 | 0,1073 |
| *California* (`` `$100k` ``) | **`HistGBR`** | 0,1465 | **0,0623** | 0,1441 | **0,1479** | 0,1418 | **0,0863** | **0,0988** |
| *California* (`` `$100k` ``) | `RF` / `QRF` | 0,1648 | 0,0646 | 0,1610 | 0,1524 | 0,1572 | 0,0875 | 0,1015 |

![Comparação de Pinball Loss entre famílias e quantis](../results/figures/pinball_loss_comparison.png)

*Figura 5 — *Pinball Loss* em $\tau \in \{0{,}1,\, 0{,}5,\, 0{,}9\}$ para as quatro famílias afinadas (menor é melhor), com referência losango para o melhor modelo MSE afinado de cada dataset (`HistGBR` nos três casos). Fonte: `results/figures/pinball_loss_comparison.png`.*

Os resultados confirmam de forma inequívoca a especialização da função de perda:

- **Vantagem sistemática nas caudas (12/12 casos):** em todas as combinações de dataset e família, treinar para $\tau = 0{,}1$ reduz a *Pinball Loss* $L_{0,1}$ entre **13,57%** (`Energy`/`HistGBR`) e **65,98%** (`California`/`Linear`) face às previsões MSE da mesma família; para $\tau = 0{,}9$, a redução em $L_{0,9}$ varia entre **36,73%** (`California`/`GBR`) e **70,35%** (`Energy`/`Linear`).
- **Melhores famílias por dataset:** em termos de `mean_quantile_pinball`, o `HistGBR` lidera em *Concrete* (1,1038 `MPa`) e *California* (0,0988 `` `$100k` ``), enquanto o `GBR` lidera em *Energy* (0,1016 `kWh/m²`). Em comparação com o *baseline* `GBR`, a afinação reduziu a *Pinball Loss* média em todos os datasets (−0,2953 `MPa`, −0,0750 `kWh/m²` e −0,0199 `` `$100k` ``).
- **Competitividade da `QRF` em caudas específicas:** apesar de usar divisões guiadas por variância (MSE), a `QRF` obteve a **melhor perda individual** em *Concrete* $\tau = 0{,}1$ (0,8159 `MPa`) e em *Energy* $\tau = 0{,}9$ (0,0692 `kWh/m²`), além de ficar muito próxima do `HistGBR` em *California* (média de 0,1015 vs. 0,0988 `` `$100k` ``).

### 5.4. Intervalos de Previsão Centrais de 80% (PICP, MPIW e Visualização)

A Tabela 7 resume o desempenho bruto (pré-ordenação) dos intervalos de previsão centrais $[\hat{q}_{0,1},\, \hat{q}_{0,9}]$ em termos de cobertura (`PICP`), desvio face ao nível nominal de 80%, largura média (`MPIW`) e taxa de cruzamento (`tuned_metrics.csv`).

**Tabela 7 — Qualidade dos intervalos centrais de 80% e cruzamento bruto (`tuned_metrics.csv`).**

| Dataset (unidade) | Família | PICP 80% (%) | Desvio vs. 80% (pp) | MPIW | Cruzamento (%) | N.º amostras com cruzamento |
|---|---|---:|---:|---:|---:|---:|
| *Concrete* (`MPa`, $n = 206$) | Linear (`Ridge` / `QR`) | 81,07 | +1,07 | 27,17 | **0,00** | 0 |
| *Concrete* (`MPa`, $n = 206$) | `GBR` | 63,11 | −16,89 | 9,78 | 15,53 | 32 |
| *Concrete* (`MPa`, $n = 206$) | `HistGBR` | 58,25 | −21,75 | 8,83 | 17,48 | 36 |
| *Concrete* (`MPa`, $n = 206$) | **`RF` / `QRF`** | **82,52** | +2,52 | **13,27** | **0,00** | 0 |
| *Energy* (`kWh/m²`, $n = 154$) | **Linear (`Ridge` / `QR`)** | **77,27** | −2,73 | 6,70 | **0,00** | 0 |
| *Energy* (`kWh/m²`, $n = 154$) | `GBR` | 66,88 | −13,12 | 1,05 | 12,99 | 20 |
| *Energy* (`kWh/m²`, $n = 154$) | `HistGBR` | 54,55 | −25,45 | 1,05 | 18,18 | 28 |
| *Energy* (`kWh/m²`, $n = 154$) | `RF` / `QRF` | 68,18 | −11,82 | 0,81 | **0,00** | 0 |
| *California* (`` `$100k` ``, $n = 4\,128$) | **Linear (`Ridge` / `QR`)** | **79,89** | −0,11 | 1,63 | 0,12 | 5 |
| *California* (`` `$100k` ``, $n = 4\,128$) | `GBR` | 74,20 | −5,80 | 0,98 | 2,45 | 101 |
| *California* (`` `$100k` ``, $n = 4\,128$) | `HistGBR` | 70,35 | −9,65 | 0,85 | 2,96 | 122 |
| *California* (`` `$100k` ``, $n = 4\,128$) | `RF` / `QRF` | 87,79 | +7,79 | 1,20 | **0,00** | 0 |

![Comparação de PICP e MPIW entre as 4 famílias afinadas](../results/figures/model_comparison_intervals.png)

*Figura 6 — Cobertura (PICP com alvo nominal de 80% a tracejado vermelho) e largura média (MPIW) dos intervalos de previsão nas quatro famílias afinadas, comparadas ao baseline `GBR` sem afinação (linha pontilhada). Fonte: `results/figures/model_comparison_intervals.png`.*

Emerge aqui o **contraste mais importante do estudo**: os modelos que minimizam a *Pinball Loss* média (`HistGBR` e `GBR`) **não são** os que produzem intervalos mais bem calibrados em cobertura. Pelo contrário, face ao *baseline* sem afinação, o `GBR` afinado reduziu o `MPIW` (−4,32 `MPa`, −1,71 `kWh/m²` e −0,29 `` `$100k` ``), mas viu o `PICP` cair em **−4,37 pp** em *Concrete*, **−11,69 pp** em *Energy* e **−2,64 pp** em *California*, acompanhado por aumentos na taxa de cruzamento (+8,74 pp, +1,30 pp e +1,07 pp, respetivamente).

As Figuras 7, 8 e 9 ilustram os intervalos de 80% produzidos pelo melhor modelo segundo `mean_quantile_pinball` em cada dataset. Para evitar viés de seleção (*cherry-picking*), as 60 observações exibidas em cada gráfico foram sorteadas aleatoriamente do conjunto de teste com semente fixa (`sample(n=60, random_state=42)`) e ordenadas pelo valor real $y_{\text{real}}$.

![Intervalos de previsão 80% do melhor modelo em Concrete Strength](../results/figures/prediction_intervals_best_concrete.png)

*Figura 7 — Intervalos de previsão de 80% em Concrete Strength pelo melhor modelo em Pinball Loss média (`HistGBR`: média 1,104 `MPa`; PICP total 58,3%, MPIW 8,83 `MPa`; PICP na amostra exibida 66,7%). Fonte: `results/figures/prediction_intervals_best_concrete.png`.*

![Intervalos de previsão 80% do melhor modelo em Energy Efficiency](../results/figures/prediction_intervals_best_energy.png)

*Figura 8 — Intervalos de previsão de 80% em Energy Efficiency pelo melhor modelo em Pinball Loss média (`GBR`: média 0,102 `kWh/m²`; PICP total 66,9%, MPIW 1,05 `kWh/m²`; PICP na amostra exibida 68,3%). Fonte: `results/figures/prediction_intervals_best_energy.png`.*

![Intervalos de previsão 80% do melhor modelo em California Housing](../results/figures/prediction_intervals_best_california.png)

*Figura 9 — Intervalos de previsão de 80% em California Housing pelo melhor modelo em Pinball Loss média (`HistGBR`: média 0,099 `` `$100k` ``; PICP total 70,3%, MPIW 0,85 `` `$100k` ``; PICP na amostra exibida 70,0%), com linha tracejada no limite superior `5.0`. Fonte: `results/figures/prediction_intervals_best_california.png`.*

Visualmente, em *Concrete* (Figura 7) e *Energy* (Figura 8) as bandas do *boosting* afinado revelam-se notoriamente estreitas face à dispersão residual, deixando várias observações fora dos limites tanto nos extremos como no interior da distribuição; em *California* (Figura 9), destaca-se a heteroscedasticidade acentuada (intervalos muito estreitos abaixo de `1.0` e mais largos entre `2.0` e `4.5`) bem como a falha sistemática de cobertura junto ao limite superior `5.0`.

---

## 6. Discussão

Nesta secção distinguem-se explicitamente os **resultados observados** (medidos diretamente nos CSVs em `results/metrics/`) das **hipóteses explicativas** avançadas para os interpretar.

### 6.1. Calibração Separada das Caudas e Sub-cobertura do `GBR`/`HistGBR`

Um valor de PICP próximo de 80% pode ocultar enviesamentos simétricos ou opostos nas duas caudas (por exemplo, 20% de falha apenas numa cauda). A Tabela 8 e a Figura 10 apresentam a calibração individual das caudas (`results/metrics/tail_calibration.csv`).

**Tabela 8 — Calibração separada das caudas em previsões brutas (`tail_calibration.csv`).**

| Dataset | Família | Emp. $\le q_{0,1}$ (%) | Emp. $\le q_{0,5}$ (%) | Emp. $\le q_{0,9}$ (%) | Falha inf. $y < q_{0,1}$ (%) | Falha sup. $y > q_{0,9}$ (%) | Desvio méd. abs. caudas (pp) | PICP (%) | MPIW |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Concrete* | Linear | 7,77 | 53,40 | 88,83 | 7,77 | 11,17 | 2,27 | 81,07 | 27,17 |
| *Concrete* | `GBR` | 20,39 | 42,23 | 83,50 | 20,39 | 16,50 | 8,22 | 63,11 | 9,78 |
| *Concrete* | `HistGBR` | 22,33 | 48,54 | 80,58 | 22,33 | 19,42 | 7,73 | 58,25 | 8,83 |
| *Concrete* | `RF` / `QRF` | 8,25 | 53,88 | 86,89 | 4,37 | 13,11 | 2,91 | 82,52 | 13,27 |
| *Energy* | Linear | 10,39 | 46,75 | 87,66 | 10,39 | 12,34 | 1,99 | 77,27 | 6,70 |
| *Energy* | `GBR` | 15,58 | 46,10 | 82,47 | 15,58 | 17,53 | 5,67 | 66,88 | 1,05 |
| *Energy* | `HistGBR` | 25,97 | 51,30 | 80,52 | 25,97 | 19,48 | 8,92 | 54,55 | 1,05 |
| *Energy* | `RF` / `QRF` | 22,08 | 55,19 | 87,01 | 18,83 | 12,99 | 6,75 | 68,18 | 0,81 |
| *California* | Linear | 10,20 | 49,13 | 90,09 | 10,20 | 9,91 | **0,39** | 79,89 | 1,63 |
| *California* | `GBR` | 13,57 | 50,65 | 87,57 | 13,57 | 12,43 | 2,22 | 74,20 | 0,98 |
| *California* | `HistGBR` | 15,43 | 50,82 | 85,54 | 15,43 | 14,46 | 3,57 | 70,35 | 0,85 |
| *California* | `RF` / `QRF` | 7,41 | 53,10 | 94,11 | 6,32 | 5,89 | 3,27 | 87,79 | 1,20 |

![Diagnóstico de calibração separada das caudas](../results/figures/tail_calibration.png)

*Figura 10 — Em cima: desvio assinado (empírico − nominal, em pp) para $q_{0,1}$, $q_{0,5}$ e $q_{0,9}$. Em baixo: taxas de falha inferior ($y < \hat{q}_{0,1}$) e superior ($y > \hat{q}_{0,9}$) face ao nível nominal de 10%. Fonte: `results/figures/tail_calibration.png`.*

**Resultados observados:**
- Em `GBR` e `HistGBR` afinados, a sub-cobertura não resulta de apenas uma cauda: **ambas** as caudas falham substancialmente acima de 10% nos três datasets (falha inferior entre **13,57%** e **25,97%**; falha superior entre **12,43%** e **19,48%**). O caso mais severo é o `HistGBR` em *Energy*, com 25,97% das observações abaixo de $\hat{q}_{0,1}$ e 19,48% acima de $\hat{q}_{0,9}$, produzindo PICP de apenas 54,55%.
- A família `linear` apresenta a calibração marginal mais equilibrada em todos os datasets (desvio médio absoluto das caudas de apenas **0,39 pp** em *California*, **1,99 pp** em *Energy* e **2,27 pp** em *Concrete*), porém à custa de intervalos excessivamente largos (27,17 `MPa` em *Concrete* — mais do dobro da QRF; 6,70 `kWh/m²` em *Energy* — mais de seis vezes o *boosting*; 1,63 `` `$100k` `` em *California*).
- Na `QRF`, verifica-se uma diferença mensurável entre $\mathbb{P}(y \le \hat{q}_{0,1})$ e a falha estrita $\mathbb{P}(y < \hat{q}_{0,1})$: **8,25% vs. 4,37%** em *Concrete* (8 empates exatos $y = \hat{q}_{0,1}$, i.e., 3,88%), **22,08% vs. 18,83%** em *Energy* (5 empates, 3,25%) e **7,41% vs. 6,32%** em *California* (45 empates, 1,09%). Esta diferença decorre mecanicamente do suporte discreto da QRF, que devolve valores exatos de treino $Y_i$; como o PICP utiliza intervalo fechado $[\hat{q}_{0,1}, \hat{q}_{0,9}]$, os empates contam como cobertos. Em *Concrete*, a `QRF` consegue o melhor compromisso cobertura/largura (**82,52%**, `MPIW = 13,27 MPa`), mas em *California* exibe sobre-cobertura (**87,79%**, `MPIW = 1,20 $100k` com apenas 5,89% de falha superior).

**Hipóteses explicativas:**
- A compressão dos intervalos no `GBR` e `HistGBR` afinados é compatível com **sobreajuste nas caudas** fora da amostra: como a validação cruzada selecionou invariavelmente `250` árvores/iterações e maior profundidade/folhas face ao *baseline*, os resíduos de treino diminuem drasticamente, empurrando $\hat{q}_{0,1}$ para cima e $\hat{q}_{0,9}$ para baixo em direção à mediana. Este efeito é particularmente acentuado nos conjuntos pequenos (*Concrete*, $n_{\text{treino}} = 824$; *Energy*, $n_{\text{treino}} = 614$) e atenua-se substancialmente no conjunto grande (*California*, $n_{\text{treino}} = 16\,512$, onde o `GBR` atinge 74,20% e o `HistGBR` 70,35%).
- A sobre-cobertura da `QRF` em *California* é coerente com o facto de as árvores dividirem por redução de variância (MSE) com `max_depth=20`: em regiões heterogéneas, as folhas misturam observações de treino mais dispersas, alargando os quantis empíricos de cauda. Em *Energy*, onde os dados são muito determinísticos e discretos (simulações com apenas poucas dezenas de configurações arquitetónicas), `QRF` tende a gerar folhas muito homogéneas (`MPIW = 0,81 kWh/m²`), produzindo sub-cobertura (68,18%).

### 6.2. Cruzamento de Quantis: Antes vs. Depois da Ordenação *Post-Hoc*

A Tabela 9 compara as métricas antes (brutas) e depois da ordenação *post-hoc* por observação (`results/metrics/crossing_comparison.csv`), complementada pela desagregação por par de quantis (`tuned_metrics.csv`).

**Tabela 9 — Efeito da ordenação *post-hoc* sobre o cruzamento, PICP, MPIW e *Pinball Loss* média (`crossing_comparison.csv`).**

| Dataset | Família | Cruz. bruto (%) | $q_{10}>q_{50}$ / $q_{50}>q_{90}$ / $q_{10}>q_{90}$ (%) | PICP bruto → ord. (%) | $\Delta$ PICP (pp) | MPIW bruto → ord. | $\Delta$ MPIW | Pinball méd. bruto → ord. | $\Delta$ Pinball méd. |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| *Concrete* | Linear | 0,00 | 0,00 / 0,00 / 0,00 | 81,07 → 81,07 | 0,00 | 27,17 → 27,17 | 0,0000 | 2,3711 → 2,3711 | 0,0000 |
| *Concrete* | `GBR` | 15,53 | 11,65 / 3,88 / 0,49 | 63,11 → 66,02 | +2,91 | 9,78 → 9,95 | +0,1702 | 1,1347 → 1,1120 | −0,0227 |
| *Concrete* | `HistGBR` | 17,48 | 7,77 / 9,71 / 0,00 | 58,25 → 60,68 | +2,43 | 8,83 → 9,12 | +0,2870 | 1,1038 → 1,0655 | −0,0383 |
| *Concrete* | `RF` / `QRF` | **0,00** | 0,00 / 0,00 / 0,00 | 82,52 → 82,52 | 0,00 | 13,27 → 13,27 | 0,0000 | 1,2097 → 1,2097 | 0,0000 |
| *Energy* | Linear | 0,00 | 0,00 / 0,00 / 0,00 | 77,27 → 77,27 | 0,00 | 6,70 → 6,70 | 0,0000 | 0,6199 → 0,6199 | 0,0000 |
| *Energy* | `GBR` | 12,99 | 6,49 / 6,49 / 1,30 | 66,88 → 69,48 | +2,60 | 1,05 → 1,07 | +0,0136 | 0,1016 → 0,0998 | −0,0018 |
| *Energy* | `HistGBR` | 18,18 | 12,34 / 6,49 / 1,95 | 54,55 → 57,79 | +3,25 | 1,05 → 1,07 | +0,0223 | 0,1074 → 0,1044 | −0,0030 |
| *Energy* | `RF` / `QRF` | **0,00** | 0,00 / 0,00 / 0,00 | 68,18 → 68,18 | 0,00 | 0,81 → 0,81 | 0,0000 | 0,1208 → 0,1208 | 0,0000 |
| *California* | Linear | 0,12 | 0,10 / 0,02 / 0,02 | 79,89 → 79,89 | 0,00 | 1,63 → 1,63 | +0,0005 | 0,1667 → 0,1667 | −0,0001 |
| *California* | `GBR` | 2,45 | 1,07 / 1,41 / 0,27 | 74,20 → 74,93 | +0,73 | 0,98 → 0,98 | +0,0015 | 0,1073 → 0,1071 | −0,0002 |
| *California* | `HistGBR` | 2,96 | 1,41 / 1,60 / 0,29 | 70,35 → 71,05 | +0,70 | 0,85 → 0,85 | +0,0017 | 0,0988 → 0,0986 | −0,0002 |
| *California* | `RF` / `QRF` | **0,00** | 0,00 / 0,00 / 0,00 | 87,79 → 87,79 | 0,00 | 1,20 → 1,20 | 0,0000 | 0,1015 → 0,1015 | 0,0000 |

![Taxa de cruzamento e impacto da ordenação post-hoc no PICP](../results/figures/crossing_before_after_sorting.png)

*Figura 11 — Em cima: taxa bruta de cruzamento de quantis. Em baixo: PICP 80% antes (azul) e depois (verde) da ordenação post-hoc por observação. Fonte: `results/figures/crossing_before_after_sorting.png`.*

**Resultados observados:**
- A `QRF` confirmou **0,00% de cruzamento** nos três conjuntos de dados, validando empiricamente a garantia teórica da FDA partilhada (Meinshausen, 2006). A família `linear` apresentou 0,00% em *Concrete* e *Energy*, e apenas 0,12% (5 em 4 128) em *California*.
- No `GBR` e `HistGBR`, o cruzamento atingiu **12,99% a 18,18%** nos dois datasets mais pequenos e **2,45% a 2,96%** em *California*. Predominam os cruzamentos adjacentes ($\hat{q}_{0,1} > \hat{q}_{0,5}$ e $\hat{q}_{0,5} > \hat{q}_{0,9}$), enquanto a inversão extrema $\hat{q}_{0,1} > \hat{q}_{0,9}$ permaneceu reduzida (0,00% a 1,95%).
- A ordenação *post-hoc* eliminou 100% dos cruzamentos e, **em todos os casos afetados**, produziu simultaneamente **aumento do PICP** (+2,43 a +3,25 pp em *Concrete* e *Energy*; +0,70 a +0,73 pp em *California*) e **redução da *Pinball Loss* média** (destacando-se −0,0383 `MPa` no `HistGBR` e −0,0227 `MPa` no `GBR` em *Concrete*), com um acréscimo modesto no `MPIW`. Este comportamento é consistente com os resultados teóricos de rearranjo monótono de Chernozhukov, Fernández-Val e Galichon (2010). Contudo, a ordenação não resolve a sub-cobertura estrutural do *boosting* (mesmo ordenado, o `HistGBR` mantém 57,79% em *Energy* e 60,68% em *Concrete*).

### 6.3. Impacto da Censura Superior no *California Housing*

A Tabela 10 separa o conjunto de teste de *California Housing* entre observações **não censuradas** (`y < 5.0`, $n = 3\,944$, 95,54%) e **censuradas** (`y >= 5.0`, $n = 184$, 4,46%, das quais `179` em `5.00001` e `5` em `5.0`), com base em `results/metrics/california_censoring_analysis.csv`.

**Tabela 10 — Comparação entre observações não censuradas e censuradas em *California Housing* (`california_censoring_analysis.csv`).**

| Família | Subconjunto ($n$) | PICP (%) | PICP ord. (%) | MPIW | Cruz. (%) | $L_{0,1}$ | $L_{0,5}$ | $L_{0,9}$ | Pinball Média | $\bar{\hat{q}}_{0,9}$ | $\hat{q}_{0,9} \ge 5{,}0$ (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear | Não cens. (3 944) | 81,36 | 81,36 | 1,59 | 0,13 | 0,0836 | 0,2310 | 0,1329 | 0,1492 | 2,86 | 1,72 |
| Linear | Censurado (184) | **48,37** | 48,37 | 2,44 | 0,00 | 0,2322 | 0,7928 | **0,6054** | 0,5435 | 5,16 | 51,63 |
| `GBR` | Não cens. (3 944) | 76,45 | 76,55 | 0,96 | 1,70 | 0,0610 | 0,1509 | 0,0879 | 0,0999 | 2,48 | 1,77 |
| `GBR` | Censurado (184) | **26,09** | 40,22 | 1,21 | **18,48** | 0,1464 | 0,3946 | **0,2550** | 0,2653 | 4,77 | 63,04 |
| `HistGBR` | Não cens. (3 944) | 72,69 | 72,82 | 0,83 | 2,33 | 0,0587 | 0,1388 | 0,0797 | 0,0924 | 2,38 | 1,57 |
| `HistGBR` | Censurado (184) | **20,11** | 33,15 | 1,16 | **16,30** | 0,1394 | 0,3435 | **0,2278** | 0,2369 | 4,78 | 59,24 |
| `RF` / `QRF` | Não cens. (3 944) | 88,01 | 88,01 | 1,19 | 0,00 | 0,0604 | 0,1439 | 0,0859 | 0,0967 | 2,60 | 6,34 |
| `RF` / `QRF` | Censurado (184) | **83,15** | 83,15 | 1,43 | **0,00** | 0,1561 | 0,3351 | **0,1212** | 0,2041 | 4,87 | 83,15 |

![Impacto da censura superior em California Housing](../results/figures/california_censoring_impact.png)

*Figura 12 — Comparação entre observações não censuradas (`y < 5.0`, $n = 3\,944$) e censuradas (`y >= 5.0`, $n = 184$) em California Housing: PICP, MPIW, Pinball Loss média e Pinball Loss de cauda superior ($\tau = 0{,}9$). Fonte: `results/figures/california_censoring_impact.png`.*

**Resultados observados e verificação numérica adicional:**
- Nas observações censuradas, o desempenho do `GBR` e do `HistGBR` deteriora-se drasticamente: o PICP bruto cai de **76,45% para 26,09%** (`GBR`) e de **72,69% para 20,11%** (`HistGBR`); a taxa de cruzamento dispara (1,70% → **18,48%** e 2,33% → **16,30%**); e a *Pinball Loss* em $\tau = 0{,}9$ quase triplica (**2,90×** no `GBR`: 0,0879 → 0,2550; **2,86×** no `HistGBR`: 0,0797 → 0,2278).
- Uma inspeção direta às previsões brutas em `tuned_predictions.csv` revela uma nuance técnica crucial para não confundir `q90 >= 5.0` com cobertura efetiva do teto: das **116** previsões do `GBR` e **109** previsões do `HistGBR` que atingem $\hat{q}_{0,9} \ge 5{,}0$, respetivamente **68** e **72** caem na micro-faixa $[5{,}0;\; 5{,}00001)$ — falhando a cobertura estrita de `y = 5.00001`, pelo que apenas **48/184** (`GBR`) e **37/184** (`HistGBR`) atingem $\hat{q}_{0,9} \ge 5{,}00001$. Isto explica por que o PICP bruto cai para 26,09% e 20,11% apesar de $\hat{q}_{0,9} \ge 5{,}0$ ocorrer em ~60% dos casos. Além disso, nos ~37%–41% de casos em que $\hat{q}_{0,9} < 5{,}0$, a penalização assimétrica de $0{,}9$ explica o salto na perda $L_{0,9}$.
- A **`QRF`** apresenta um comportamento marcadamente superior neste regime extremo: mantém **83,15% de cobertura** (153/184 observações com $\hat{q}_{0,9} = 5{,}00001$ exatamente, `0` casos na micro-faixa $[5{,}0;\; 5{,}00001)$), **0,00% de cruzamento** e o menor aumento relativo em $L_{0,9}$ (**1,41×**: 0,0859 → 0,1212).
- A família **`linear`** sofre o maior aumento relativo em $L_{0,9}$ (**4,55×**: 0,1329 → 0,6054), e o PICP cai de 81,36% para **48,37%**, mesmo extrapolando acima do teto ($\bar{\hat{q}}_{0,9} = 5{,}16$).

**Hipóteses explicativas:**
- A diferença entre a QRF e os modelos de *boosting* decorre do mecanismo de previsão: como a QRF extrai quantis exatamente do suporte discreto de treino, assim que o peso acumulado das folhas que atingem `5.00001` supera 10%, o quantil 0,9 assume exatamente o valor `5.00001`. Em contraste, os modelos de *boosting* somam pequenas atualizações contínuas de árvores que podem ficar frações decimais abaixo de `5.00001` ou subestimar o teto quando a folha mistura blocos censurados e não censurados. Na família `linear`, a extrapolação reta não consegue modelar o achatamento provocado pelo teto, errando simultaneamente por defeito e por excesso.

### 6.4. Auditoria de Duplicados no *Concrete Strength*

Conforme identificado na Secção 3.3, o *Concrete Strength* contém **25 linhas duplicadas exatas em excesso** (11 grupos, 36 linhas no total). O cruzamento com `data/processed/concrete_split_indices.json` (`concrete_duplicates_groups.csv`) mostra que **7 grupos** ficaram inteiramente no treino, **0** ficaram inteiramente no teste e **4 grupos** ficaram divididos entre treino e teste — correspondendo a apenas **6 observações de teste (2,91%)**, listadas na Tabela 11.

**Tabela 11 — Grupos de linhas duplicadas exatas divididos entre treino e teste em *Concrete Strength* (`concrete_duplicates_groups.csv`).**

| `group_id` | Dimensão | No treino | No teste | Alvo (`MPa`) | Índices de treino | Índices de teste |
|---:|---:|---:|---:|---:|---|---|
| 1 | 3 | 2 | 1 | 33,40 | `[77, 80]` | `[72]` |
| 2 | 4 | 2 | 2 | 35,30 | `[83, 91]` | `[86, 88]` |
| 3 | 3 | 2 | 1 | 49,20 | `[95, 103]` | `[100]` |
| 4 | 3 | 1 | 2 | 55,90 | `[111]` | `[106, 109]` |

A Tabela 12 avalia o impacto de excluir estas 6 observações potencialmente afetadas por fuga de duplicados (`results/metrics/concrete_duplicates_impact.csv`).

**Tabela 12 — Impacto da exclusão das 6 linhas de teste duplicadas em *Concrete Strength* (`concrete_duplicates_impact.csv`).**

| Família | Subconjunto ($n$) | MSE RMSE | $q_{0,5}$ RMSE | MSE MAE | $q_{0,5}$ MAE | Pinball Média | PICP (%) | $\Delta$ MSE RMSE | $\Delta$ $q_{0,5}$ RMSE | $\Delta$ Pinball Média | $\Delta$ PICP (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Linear | `all_test` (206) | 9,7964 | 11,0474 | 7,7462 | 7,8586 | 2,3711 | 81,07 | 0,0000 | 0,0000 | 0,0000 | 0,00 |
| Linear | `unseen_test` (200) | 9,6765 | 10,9918 | 7,6420 | 7,7645 | 2,3497 | 81,00 | −0,1199 | −0,0556 | −0,0214 | −0,07 |
| Linear | `leaked_test_only` (6) | 13,1826 | 12,7627 | 11,2202 | 10,9933 | 3,0833 | 83,33 | +3,3862 | +1,7153 | +0,7122 | +2,27 |
| `GBR` | `all_test` (206) | 4,4867 | 4,7907 | 3,0815 | 3,3607 | 1,1347 | 63,11 | 0,0000 | 0,0000 | 0,0000 | 0,00 |
| `GBR` | `unseen_test` (200) | 4,3845 | 4,8198 | 3,0206 | 3,3868 | 1,1377 | 63,50 | −0,1022 | +0,0292 | +0,0029 | +0,39 |
| `GBR` | `leaked_test_only` (6) | 7,0964 | 3,6890 | 5,1101 | 2,4918 | 1,0371 | 50,00 | +2,6097 | −1,1017 | −0,0976 | −13,11 |
| `HistGBR` | `all_test` (206) | 4,4022 | 4,2412 | 2,8304 | 2,8166 | 1,1038 | 58,25 | 0,0000 | 0,0000 | 0,0000 | 0,00 |
| `HistGBR` | `unseen_test` (200) | 4,2979 | 4,2974 | 2,7664 | 2,8735 | 1,1163 | 58,50 | −0,1043 | +0,0562 | +0,0125 | +0,25 |
| `HistGBR` | `leaked_test_only` (6) | 7,0448 | 1,4135 | 4,9650 | 0,9228 | 0,6888 | 50,00 | +2,6426 | −2,8277 | −0,4151 | −8,25 |
| `RF` / `QRF` | `all_test` (206) | 5,5491 | 5,2926 | 3,8006 | 3,5446 | 1,2097 | 82,52 | 0,0000 | 0,0000 | 0,0000 | 0,00 |
| `RF` / `QRF` | `unseen_test` (200) | 5,4121 | 5,2831 | 3,7494 | 3,5539 | 1,2150 | 82,00 | −0,1371 | −0,0095 | +0,0053 | −0,52 |
| `RF` / `QRF` | `leaked_test_only` (6) | 8,9928 | 5,6003 | 5,5057 | 3,2333 | 1,0317 | 100,00 | +3,4437 | +0,3077 | −0,1780 | +17,48 |

**Resultados observados:**
- Excluir as 6 linhas duplicadas tem impacto agregado reduzido e **não altera a ordenação relativa das famílias**: $|\Delta\text{q50\_rmse}| \le 0{,}0562$ `MPa`, $|\Delta\text{mean\_pinball}| \le 0{,}0214$ `MPa` e $|\Delta\text{PICP}| \le 0{,}52$ pp.
- Contudo, surgiu um resultado aparentemente contraintuitivo: o **`mse_rmse` piorava** nas 6 linhas duplicadas em *todas* as famílias (de modo que ao excluí-las o `mse_rmse` desce entre −0,1022 e −0,1371 `MPa`), enquanto no `HistGBR` o `q50_rmse` nessas mesmas 6 linhas era baixíssimo (1,4135 vs. 7,0448 `MPa` do MSE!).
- **Causa verificada nos dados:** as duas linhas de teste **`106` e `109`** (grupo 4, $y = 55{,}90$ `MPa`) partilham exatamente as mesmas 8 *features* não só com o duplicado de treino `111` ($55{,}90$ `MPa`), mas também com a observação de treino **`114`**, que regista o valor discrepante **$22{,}90$ `MPa`** (um dos 9 grupos com *features* idênticas e alvo distinto). No `HistGBR`, essa observação discrepante arrasta a previsão da média condicional para **`43,91` `MPa`** (erro de −11,99 `MPa`), ao passo que a previsão da mediana condicional se mantém em **`53,50` `MPa`** (erro de apenas −2,40 `MPa`). Esta é uma ilustração empírica direta da **robustez da mediana face ao MSE** em presença de ruído/conflito de rótulo — e explica porque, retiradas essas 6 linhas (`unseen_test`, $n = 200$), `HistGBR` passa a apresentar um empate virtual em RMSE (MSE: **4,2979** vs. $q_{0,5}$: **4,2974 `MPa`**).

### 6.5. Ablação de `StandardScaler` nas Árvores

A Tabela 13 reporta a comparação direta entre treinar os modelos de árvores com `StandardScaler` (protocolo principal) e diretamente sobre as *features* originais sem escalonamento, reutilizando os mesmos hiperparâmetros ótimos (`results/metrics/scaler_ablation.csv`).

**Tabela 13 — Ablação de `StandardScaler` nos modelos baseados em árvores (`Delta = Sem Scaler − Com Scaler`, `scaler_ablation.csv`).**

| Dataset | Família | MSE RMSE (com) | MSE RMSE (sem) | $\Delta$ MSE RMSE | $\Delta$ $q_{0,5}$ RMSE | $\Delta$ Pinball Média | $\Delta$ PICP (pp) | $\Delta$ MPIW | Máx. $|\Delta y_{\text{MSE}}|$ | Máx. $|\Delta \hat{q}_{0,5}|$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Concrete* | `GBR` | 4,486749 | 4,485663 | −0,001086 | +0,000102 | +0,000523 | 0,00 | −0,000601 | 0,154596 | 0,123367 |
| *Concrete* | `HistGBR` | 4,402237 | 4,402332 | +0,000095 | +0,000001 | −0,000001 | 0,00 | −0,000166 | 0,157559 | 0,003249 |
| *Concrete* | `RF` / `QRF` | 5,549116 | 5,547572 | −0,001543 | +0,001955 | −0,003113 | +0,49 | +0,007330 | 0,206250 | 1,120000 |
| *Energy* | `GBR` | 0,417888 | 0,417585 | −0,000303 | −0,000013 | +0,000005 | 0,00 | +0,000017 | 0,152400 | 0,012795 |
| *Energy* | `HistGBR` | 0,352588 | 0,352588 | **0,000000** | **0,000000** | **0,000000** | **0,00** | **0,000000** | **0,000000** | **0,000000** |
| *Energy* | `RF` / `QRF` | 0,511889 | 0,504072 | −0,007817 | +0,003518 | +0,000446 | −1,30 | +0,002662 | 0,527700 | 1,190000 |
| *California* | `GBR` | 0,459882 | 0,460007 | +0,000125 | −0,000030 | −0,000004 | −0,02 | −0,000008 | 0,193317 | 0,066953 |
| *California* | `HistGBR` | 0,437886 | 0,437886 | **0,000000** | **0,000000** | **0,000000** | **0,00** | **0,000000** | **0,000000** | **0,000000** |
| *California* | `RF` / `QRF` | 0,495769 | 0,495960 | +0,000192 | +0,000243 | +0,000030 | +0,07 | −0,000172 | 0,063490 | 0,150010 |

**Resultados observados:** o `HistGBR` revelou-se **exatamente invariante** em *Energy* e *California* (`0,000000` em todas as métricas e previsões individuais idênticas) e praticamente idêntico em *Concrete* ($\Delta\text{Pinball Média} = -0{,}000001$). Em todas as 9 combinações, $|\Delta\text{MSE RMSE}| \le 0{,}0078$, $|\Delta\text{Pinball Média}| \le 0{,}0031$ e $|\Delta\text{PICP}| \le 1{,}30$ pp (correspondendo a 2 observações em 154 na `QRF` em *Energy*). As pequenas diferenças pontuais observadas em `GBR` e `QRF` explicam-se por arredondamento de vírgula flutuante em limiares de corte das árvores que alteram desempates raros (mais visíveis quando a árvore de folha unitária devolve saltos discretos na `QRF`). Confirma-se que o `StandardScaler` foi inócuo para as árvores e apenas mantido por uniformidade metodológica com a família `linear` e com a proposta.

### 6.6. Comparação Transversal entre Datasets e Limitações do Estudo

Relacionando as propriedades dos três conjuntos de dados com o desempenho medido:

- **Dimensão amostral ($n$):** nos dois datasets pequenos (*Concrete* e *Energy*), a maior variância amostral agravou tanto o cruzamento de quantis (12,99%–18,18% no *boosting*) como a sub-cobertura (54,55%–66,88%). Em *California* ($n = 20\,640$), o cruzamento caiu drasticamente (2,45%–2,96%) e o PICP aproximou-se dos 80% (70,35%–74,20% no *boosting*; 79,89% no `linear`).
- **Não linearidade e bimodalidade:** em *Energy* (bimodal e fortemente não linear), os modelos de árvores superam o modelo linear por uma margem muito larga (−88,35% em RMSE). Em contrapartida, a natureza discreta/quase determinística das simulações dificultou a cobertura da `QRF` (68,18%) devido a intervalos demasiado estreitos (0,81 `kWh/m²`).
- **Assimetria e censura:** em *California*, a assimetria positiva (+0,98) e o teto em `5.0` penalizaram severamente as estimativas contínuas na cauda superior, destacando a vantagem estrutural da `QRF` para respeitar exatamente o suporte observado.
- **Ruído experimental:** em *Concrete*, os 9 grupos com *features* idênticas e rótulos distintos ilustraram a superioridade prática da mediana sobre a média perante conflitos de medição.

**Limitações metodológicas:** (1) a grelha de hiperparâmetros foi mantida deliberadamente compacta (`n_estimators`/`max_iter` até `250`, sem regularização L1/L2 dedicada), sendo provável que regularização adicional ou paragem antecipada com validação interna dedicada reduzissem o sobreajuste das caudas; (2) no *boosting*, os três quantis são estimados de forma independente em vez de otimização conjunta ou com calibração *post-hoc*; (3) não se aplicou recalibração conforme (*Conformalized Quantile Regression*, Romano et al., 2019), pelo que não é possível garantir cobertura finita exata em amostra finita; (4) os resultados dizem respeito a uma única divisão 80/20 (`random_state=42`) — embora a CV de 5 folds confirme a estabilidade relativa entre famílias (`cv_results.csv`), estimar intervalos de confiança por *repeated splits* fortaleceria a inferência sobre diferenças pequenas (ex.: `GBR` vs. `HistGBR` em *Energy*).

---

## 7. Conclusão

Retomando explicitamente a pergunta de investigação — *"Em que condições a regressão quantílica oferece vantagens relativamente à minimização tradicional do erro quadrático médio (MSE), tanto na precisão pontual (mediana vs. média) como na quantificação da incerteza preditiva?"* — a evidência experimental suporta três conclusões diretas:

1. **Onde a regressão quantílica é claramente vantajosa:**
   - **Previsão de caudas e quantificação de risco:** em 12/12 combinações (3 datasets × 4 famílias), otimizar a *Pinball Loss* para $\tau = 0{,}1$ e $\tau = 0{,}9$ reduziu a perda própria em **13,57%–65,98%** (cauda inferior) e **36,73%–70,35%** (cauda superior) face à previsão da média (MSE) da mesma família.
   - **Robustez pontual perante conflitos e outliers:** a mediana condicional ($\tau = 0{,}5$) venceu em MAE em 5/12 combinações e venceu mesmo em RMSE em 2/4 modelos de *Concrete Strength* (`HistGBR` e `QRF`). O grupo de teste com conflito de rótulo (`55,90` vs. `22,90` `MPa` no treino) ilustrou concretamente como a mediana absorve anomalias que distorcem fortemente a média condicional.
   - **Intervalos adaptativos e consistentes com *QRF*:** quando se exige coerência estrutural (0,00% de cruzamento) e respeito pelo suporte observado (especialmente sob censura superior), a *Quantile Regression Forest* de Meinshausen (2006) destacou-se — atingindo o melhor compromisso em *Concrete* (PICP 82,52%, MPIW 13,27 `MPa`) e preservando **83,15%** de cobertura nas observações censuradas de *California*.

2. **Onde o MSE mantém vantagem ou surgem compromissos:**
   - **Precisão pontual medida por RMSE:** o MSE permaneceu superior em **10/12** combinações, confirmando a sua adequação quando o objetivo único é minimizar o erro quadrático médio.
   - **Sub-cobertura e cruzamento no *boosting* afinado:** embora o `HistGBR` e o `GBR` dominem em RMSE, MAE e *Pinball Loss* média, a estimação independente de quantis com árvores profundas/muitas iterações produziu cruzamentos significativos (até 18,18% em *Energy*) e sub-cobertura severa em ambas as caudas (PICP entre 54,55% e 74,20%). Em contraste, a família `linear` calibrou melhor marginalmente (PICP 77,27%–81,07%), mas com intervalos excessivamente largos.
   - **Censura superior:** nas observações censuradas de *California Housing* (`MedHouseVal >= 5.0`), o *boosting* perdeu dramaticamente cobertura (20,11%–26,09%) e viu a perda $L_{0,9}$ quase triplicar, evidenciando que modelos padrão não censurados falham na cauda truncada.

3. **Recomendações práticas e trabalho futuro:**
   - Não utilizar *Pinball Loss* isoladamente para julgar a qualidade de intervalos de previsão: avaliar sempre em conjunto **PICP, MPIW, calibração separada das caudas e taxa de cruzamento**.
   - Aplicar sistematicamente **ordenação *post-hoc*** a estimadores independentes de quantis (eliminou 100% dos cruzamentos e melhorou sempre PICP e *Pinball Loss* média).
   - Como extensões diretas deste projeto, recomenda-se aplicar **Conformalized Quantile Regression (CQR)** (Romano et al., 2019) para recalibrar os intervalos estreitos do `HistGBR`/`GBR` com garantias de cobertura finita, e explorar estimadores quantílicos censurados para conjuntos de dados truncados como *California Housing*.

---

## 8. Referências

### Artigos Científicos

- Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32. https://doi.org/10.1023/A:1010933404324
- Chernozhukov, V., Fernández-Val, I., & Galichon, A. (2010). Quantile and probability curves without crossing. *Econometrica*, 78(3), 1093–1125. https://doi.org/10.3982/ECTA7880
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics*, 29(5), 1189–1232. https://doi.org/10.1214/aos/1013203451
- Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica*, 46(1), 33–50. https://doi.org/10.2307/1913643
- Meinshausen, N. (2006). Quantile regression forests. *Journal of Machine Learning Research*, 7, 983–999.
- Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized quantile regression. In *Advances in Neural Information Processing Systems (NeurIPS)*, 32.

### Fontes dos Conjuntos de Dados

- Pace, R. K., & Barry, R. (1997). Sparse spatial autoregressions. *Statistics & Probability Letters*, 33(3), 291–297. [Origem do *California Housing*, obtido via `sklearn.datasets.fetch_california_housing`].
- Tsanas, A., & Xifara, A. (2012). Accurate quantitative estimation of energy performance of residential buildings using statistical machine learning tools. *Energy and Buildings*, 49, 560–567. [UCI Machine Learning Repository, ID 242 — *Energy Efficiency*].
- Yeh, I.-C. (1998). Modeling of strength of high-performance concrete using artificial neural networks. *Cement and Concrete Research*, 28(12), 1797–1808. [UCI Machine Learning Repository, ID 165 — *Concrete Compressive Strength*].

### Software e Documentação Técnica

- Harris, C. R., et al. (2020). Array programming with NumPy. *Nature*, 585, 357–362.
- Huangfu, Q., & Hall, J. A. J. (2018). Parallelizing the dual revised simplex method. *Mathematical Programming Computation*, 10, 119–142. [Otimizador HiGHS utilizado pelo `QuantileRegressor`].
- Hunter, J. D. (2007). Matplotlib: A 2D graphics environment. *Computing in Science & Engineering*, 9(3), 90–95.
- McKinney, W. (2010). Data structures for statistical computing in Python. In *Proceedings of the 9th Python in Science Conference*, 56–61. [Pandas].
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. [Versão utilizada: `scikit-learn 1.9.1`, documentando `GradientBoostingRegressor`, `HistGradientBoostingRegressor`, `QuantileRegressor`, `Ridge`, `RandomForestRegressor` e `mean_pinball_loss`].
- Waskom, M. L. (2021). Seaborn: statistical data visualization. *Journal of Open Source Software*, 6(60), 3021.
