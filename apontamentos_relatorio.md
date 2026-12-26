# lei de Pinball Loss para um Quantil $(\tau)$
$L_{\tau(y,\hat y)}=\max\left(\tau(y-\hat y),(\tau-1)(y-\hat y)\right)$

# Estimar perfil condicional a:

- 10% $(\tau=0.1)$
- 50% $(\tau=0.5)$
- 90% $(\tau=0.9)$

A estimação do perfil condicional de uma distribuição consiste em determinar diferentes quantis de uma variável de saída (Y), condicionados às variáveis de entrada (X). Neste trabalho, consideram-se os quantis de 10%, 50% e 90% $(P_{10}$, $P_{50}$ e $P_{90})$, que representam, respetivamente, os valores abaixo dos quais se encontram 10%, 50% e 90% das observações, para determinadas condições de entrada.

Esta abordagem permite obter uma caracterização mais completa da distribuição condicional do que uma previsão pontual, fornecendo informação sobre a tendência central (mediana) e a dispersão dos valores estimados. Em particular, o intervalo entre os quantis $(P_{10})$ e $(P_{90})$ permite avaliar a variabilidade dos resultados e a incerteza associada às previsões.

# Relação entre a função de perda e a estimativa estatística

A escolha da função de perda determina diretamente a grandeza estatística que o modelo procura estimar. No caso da regressão tradicional, utiliza-se frequentemente o erro quadrático médio (Mean Squared Error ou MSE), definido por:

$L(y,\hat{y})=(y-\hat{y})^2$

O objetivo consiste em encontrar a previsão $(\hat{y})$ que minimiza o erro quadrático esperado, condicionado às variáveis de entrada $(X=x)$:

$\hat{y}^*=\arg\min_{\hat{y}}\mathbb{E}\left[(Y-\hat{y})^2\mid X=x\right]$

Derivando esta expressão relativamente a $(\hat{y})$ e igualando a zero, obtém-se:

$2\left(\hat{y}-\mathbb{E}[Y\mid X=x]\right)=0$

Consequentemente:

$\boxed{\hat{y}^*=\mathbb{E}[Y\mid X=x]}$

Assim, minimizar o erro quadrático esperado conduz à média condicional da variável de saída. Isto acontece porque a função quadrática penaliza simetricamente os desvios em relação à previsão, atribuindo maior peso aos erros de maior magnitude.

Por outro lado, na regressão quantílica utiliza-se a Pinball Loss, cuja expressão é:

$
L_\tau(y,\hat{y})=
\begin{cases}
\tau(y-\hat{y}), & y\geq\hat{y}\
(1-\tau)(\hat{y}-y), & y<\hat{y}
\end{cases}
$

Neste caso, pretende-se encontrar a previsão que minimiza a perda esperada:

$\hat{y}^*=\arg\min_{\hat{y}}\mathbb{E}[L_\tau(Y,\hat{y})\mid X=x]$

Assumindo uma distribuição condicional contínua, a derivada desta expressão relativamente a $(\hat{y})$ é:

$F_{Y|X}(\hat{y}|x)-\tau$

Igualando a derivada a zero, obtém-se:

$F_{Y|X}(\hat{y}|x)=\tau$

Pela definição da função de distribuição acumulada, conclui-se que:

$\boxed{\hat{y}^*=Q_\tau(Y|X=x)}$

Deste modo, minimizar a Pinball Loss conduz ao quantil condicional correspondente ao valor de $(\tau)$. Esta propriedade resulta da penalização assimétrica dos desvios: por exemplo, para $(\tau=0.9)$, uma previsão inferior ao valor observado é penalizada com um peso de 0.9, enquanto uma previsão superior é penalizada com um peso de 0.1. Consequentemente, o modelo é incentivado a produzir estimativas para as quais aproximadamente 90% das observações ficam abaixo do valor previsto.

Em síntese, enquanto o erro quadrático médio procura estimar a média condicional, a Pinball Loss permite estimar diretamente diferentes quantis condicionais. Assim, utilizando valores distintos de $(\tau)$, como 0.1, 0.5 e 0.9, é possível caracterizar diferentes regiões da distribuição condicional, obtendo uma representação mais completa da variabilidade e incerteza associadas às previsões.

# Pimball Loss é assimétrica

A Pinball Loss é assimétrica, ou seja, não penaliza da mesma forma uma previsão acima ou abaixo do valor real. A proporção entre estas penalizações depende do parâmetro $(\tau)$.

Por exemplo, para $(\tau=0.9)$, subestimar o valor real tem uma penalização de 0.9 por unidade de erro, enquanto sobrestimar tem uma penalização de apenas 0.1. Desta forma, o modelo é mais penalizado quando prevê valores demasiado baixos, sendo incentivado a aumentar as suas previsões até atingir o quantil de 90%.

O inverso acontece para $(\tau=0.1)$: subestimar tem um custo de 0.1, enquanto sobrestimar tem um custo de 0.9. Para $(\tau=0.5)$, ambas as situações têm a mesma penalização, pelo que a solução corresponde à mediana.

Em suma, o parâmetro $(\tau)$ controla qual dos dois tipos de erro é mais penalizado, permitindo orientar o modelo para estimar diferentes quantis da distribuição.


# Resumo — Koenker e Bassett (1978): *Regression Quantiles*

**Referência:** Roger Koenker e Gilbert Bassett Jr. (1978), *Regression Quantiles*, Econometrica, Vol. 46, n.º 1, pp. 33–50.

Este é o artigo fundador da **Regressão Quantílica (Quantile Regression)**. A sua principal contribuição foi generalizar a regressão linear tradicional, permitindo estimar não apenas a média de uma variável dependente, mas qualquer quantil da sua distribuição condicional.

A ideia central é simples:

- A regressão linear tradicional procura explicar o valor médio de \(Y\) em função de determinadas variáveis \(X\).
- A regressão quantílica permite explicar diferentes posições da distribuição de \(Y\), como a mediana, o percentil 10 ou o percentil 90.

Isto permite obter uma descrição muito mais completa dos dados.

## 1. O problema que os autores pretendiam resolver

Na altura, o método mais utilizado para estimar modelos de regressão era o método dos mínimos quadrados (Ordinary Least Squares — OLS).

Este método determina os parâmetros da regressão minimizando a soma dos erros ao quadrado:

\[
\hat{\beta}_{OLS}=
\arg\min_{\beta}
\sum_{i=1}^{n}(y_i-x_i^T\beta)^2
\]

O problema é que elevar os erros ao quadrado faz com que observações muito afastadas da estimativa tenham uma influência particularmente elevada.

Por exemplo, um erro de 10 contribui com 100 para a função de custo, enquanto um erro de 2 contribui apenas com 4.

Os autores identificaram duas limitações importantes:

- **Sensibilidade a valores extremos (outliers):** algumas observações podem influenciar excessivamente os parâmetros estimados.
- **Dependência da distribuição dos erros:** o desempenho dos mínimos quadrados pode deteriorar-se significativamente quando os erros não seguem uma distribuição Gaussiana.

A questão que os autores procuraram resolver foi:

*Será possível desenvolver um método de regressão que não esteja limitado à estimação da média e que apresente maior robustez perante diferentes distribuições dos dados?*

## 2. A ideia fundamental: generalizar os quantis

Os autores começaram por analisar um problema mais simples: estimar quantis de uma amostra sem recorrer diretamente à ordenação dos valores.

Considere-se uma amostra de observações \(y_1,\ldots,y_n\).

É possível demonstrar que o quantil de ordem \(\tau\) pode ser obtido através da minimização de uma função de custo assimétrica:

\[
\hat q_\tau =
\arg\min_q
\sum_{i=1}^{n}
\rho_\tau(y_i-q)
\]

em que:

\[
\rho_\tau(u)=
\begin{cases}
\tau u, & u\geq 0\\
(\tau-1)u, & u<0
\end{cases}
\]

Esta função é precisamente a **Pinball Loss**.

A interpretação é importante:

- Se \(\tau=0.5\), os erros positivos e negativos têm o mesmo peso. A solução é a mediana.
- Se \(\tau=0.9\), subestimar uma observação custa mais do que sobrestimar. A solução tende a posicionar-se no percentil 90.
- Se \(\tau=0.1\), sobrestimar custa mais do que subestimar. A solução tende a posicionar-se no percentil 10.

Assim, os autores demonstraram que os quantis podem ser estimados através de um problema de otimização, e não apenas através da ordenação dos dados.

## 3. A contribuição principal: Regression Quantiles

O passo seguinte foi generalizar esta ideia para a regressão linear.

Em vez de estimar um único valor \(q_\tau\), pretende-se estimar um conjunto de parâmetros que permita determinar o quantil de \(Y\) em função das variáveis explicativas \(X\).

O modelo passa a ser:

\[
Q_Y(\tau\mid X=x)=x^T\beta(\tau)
\]

em que:

- \(Q_Y(\tau\mid X=x)\) representa o quantil condicional de ordem \(\tau\);
- \(x\) representa as variáveis explicativas;
- \(\beta(\tau)\) representa os parâmetros da regressão para esse quantil.

Os parâmetros são determinados através da minimização:

\[
\boxed{
\hat{\beta}(\tau)=
\arg\min_{\beta}
\sum_{i=1}^{n}
\rho_\tau(y_i-x_i^T\beta)
}
\]

Esta é a formulação fundamental da regressão quantílica.

A grande diferença relativamente à regressão tradicional é que **cada quantil pode ter os seus próprios parâmetros**.

Por exemplo, podemos construir três modelos:

\[
Q_Y(0.1\mid X=x)=x^T\beta(0.1)
\]

\[
Q_Y(0.5\mid X=x)=x^T\beta(0.5)
\]

\[
Q_Y(0.9\mid X=x)=x^T\beta(0.9)
\]

Cada modelo descreve uma região diferente da distribuição condicional de \(Y\).

**Exemplo intuitivo:**

Imagina que queremos estudar a relação entre o rendimento e os anos de experiência profissional.

- A regressão da média estima como varia o rendimento médio com a experiência.
- A regressão do quantil 0.1 estima como varia o rendimento dos trabalhadores que se encontram na região inferior da distribuição.
- A regressão do quantil 0.9 estima como varia o rendimento dos trabalhadores que se encontram na região superior da distribuição.

É possível que a experiência tenha efeitos diferentes nos vários quantis. Uma única regressão da média não consegue revelar essa diferença.

## 4. Relação com os mínimos quadrados e os mínimos desvios absolutos

Um resultado importante do artigo é que diferentes métodos de estimação podem ser vistos como casos particulares de funções de perda.

| Método | Função de perda | Estimativa |
|---|---|---|
| Mínimos quadrados (OLS) | Erro ao quadrado | Média condicional |
| Mínimos desvios absolutos (LAD) | Erro absoluto | Mediana condicional |
| Regressão quantílica | Pinball Loss | Quantil condicional |

Em particular, quando:

\[
\tau=0.5
\]

a Pinball Loss torna-se proporcional ao erro absoluto:

\[
\rho_{0.5}(u)=0.5|u|
\]

Consequentemente, minimizar a Pinball Loss para \(\tau=0.5\) equivale a minimizar a soma dos erros absolutos.

Este método é conhecido como Least Absolute Deviations (LAD).

A regressão quantílica generaliza, portanto, a regressão da mediana para qualquer quantil entre 0 e 1.

## 5. Robustez e desempenho estatístico

Uma parte importante do artigo é dedicada ao estudo das propriedades estatísticas dos estimadores propostos.

Os autores analisam, nomeadamente:

**Robustez:** a utilização de erros absolutos ou de funções de perda assimétricas evita que os erros de grande magnitude sejam elevados ao quadrado. Isto reduz a influência que observações extremas podem exercer sobre a estimação.

**Equivariância:** estudam como os parâmetros estimados se comportam perante transformações dos dados, como alterações de escala e translações.

**Distribuição assintótica:** demonstram propriedades da distribuição dos estimadores quando o número de observações aumenta, permitindo estudar a sua consistência e construir inferência estatística.

**Eficiência estatística:** mostram que, para modelos com erros Gaussianos, os estimadores propostos podem apresentar eficiência comparável à dos mínimos quadrados. Para uma classe alargada de distribuições não Gaussianas, podem apresentar melhor desempenho.

Uma observação importante: os autores não afirmam que a regressão quantílica é sempre superior à regressão linear tradicional. O argumento é que oferece uma alternativa com propriedades interessantes quando não podemos assumir que os dados seguem uma distribuição Gaussiana.

## 6. Como resolver computacionalmente o problema?

Outro contributo interessante do artigo é demonstrar que a estimação dos quantis de regressão pode ser formulada como um problema de programação linear.

Isto é relevante porque a função de perda é linear por partes, permitindo utilizar algoritmos de otimização linear para encontrar os parâmetros ótimos.

Os autores apresentam uma formulação equivalente à minimização da Pinball Loss, separando os resíduos positivos e negativos.

Esta abordagem tornou possível resolver problemas de regressão quantílica de forma sistemática, mesmo antes de existirem as ferramentas computacionais modernas.

## 7. Conclusões e importância do artigo

As principais conclusões de Koenker e Bassett (1978) são:

1. Os quantis podem ser determinados através de um problema de minimização, utilizando uma função de perda assimétrica.
2. Este princípio pode ser generalizado da estimação de quantis de uma amostra para modelos de regressão linear.
3. A regressão quantílica fornece uma descrição mais completa da distribuição condicional de \(Y\) dado \(X\), oferecendo maior robustez perante valores extremos e distribuições de erro não Gaussianas.
4. O problema de estimação pode ser formulado e resolvido de forma exata através de programação linear, viabilizando a sua aplicação sistemática.

---

# Resumo — Meinshausen (2006): *Quantile Regression Forests*

**Referência:** Nicolai Meinshausen (2006), *Quantile Regression Forests*, Journal of Machine Learning Research (JMLR), Vol. 7, pp. 983–999.

Este artigo generaliza as florestas aleatórias (*Random Forests*) de Breiman (2001) para a estimação não paramétrica de quantis condicionais. Em vez de recorrer à minimização direta da Pinball Loss em modelos separados para cada quantil \(\tau\), o método aproveita a própria estrutura de partições da floresta para estimar **toda a distribuição condicional** \(F(y \mid X = x)\).

A ideia central é direta:

- Uma Random Forest clássica retém apenas a **média ponderada** das observações de treino que caem nas mesmas folhas que \(x\), descartando a informação sobre a dispersão e a forma da distribuição.
- As **Quantile Regression Forests (QRF)** preservam **todas as observações** de treino associadas a cada folha, permitindo reconstruir a função de distribuição acumulada (FDA) condicional e extrair qualquer quantil \(\tau \in (0,1)\).

## 1. O problema que o autor pretendia resolver

No contexto de regressão não paramétrica de elevada dimensão, as Random Forests destacam-se pela precisão na previsão da média condicional \(\mathbb{E}[Y \mid X = x]\), pela robustez a relações não lineares e interações complexas, e pela baixa necessidade de pré-processamento.

Contudo, resumir a distribuição condicional a um único valor médio apresenta limitações relevantes:

- Não fornece informação sobre a incerteza da previsão nem sobre a amplitude de intervalos de previsão locais (heteroscedasticidade).
- Pode ocultar assimetrias ou multimodalidade na distribuição de \(Y \mid X = x\).
- Por outro lado, treinar modelos independentes para diferentes quantis (como acontece com `GradientBoostingRegressor` ou `QuantileRegressor`) pode gerar **cruzamento de quantis** (por exemplo, \(\hat{q}_{0.1}(x) > \hat{q}_{0.5}(x)\) ou \(\hat{q}_{0.5}(x) > \hat{q}_{0.9}(x)\)).

A questão colocada por Meinshausen foi:

*Como aproveitar a adaptatividade local e o desempenho empírico das Random Forests para estimar consistentemente quantis condicionais arbitrários e construir intervalos de previsão coerentes?*

## 2. A ideia fundamental: pesos adaptativos das folhas e FDA condicional

Considere-se um conjunto de treino \(\{(X_i, Y_i)\}_{i=1}^{n}\) e uma floresta de \(k\) árvores indexadas por parâmetros aleatórios \(\theta_1, \ldots, \theta_k\). Para um ponto de consulta \(x\), seja \(R_{\ell(x, \theta_t)}\) a folha (região retangular) onde \(x\) cai na árvore \(t\).

Define-se o peso de cada observação de treino \(i\) na árvore \(t\) como:

\[
w_i(x, \theta_t) =
\frac{\mathbb{1}_{\{X_i \in R_{\ell(x, \theta_t)}\}}}{\#\left\{j : X_j \in R_{\ell(x, \theta_t)}\right\}}
\]

Os pesos finais atribuídos pela floresta resultam da média sobre as \(k\) árvores:

\[
w_i(x) = \frac{1}{k} \sum_{t=1}^{k} w_i(x, \theta_t)
\]

Estes pesos são não negativos (\(w_i(x) \ge 0\)) e somam 1 (\(\sum_{i=1}^n w_i(x) = 1\)). Uma Random Forest clássica limita-se a calcular \(\hat{\mu}(x) = \sum_{i=1}^{n} w_i(x) Y_i\).

A contribuição principal de Meinshausen (2006) consiste em utilizar os **mesmos pesos adaptativos** para estimar a função de distribuição acumulada condicional:

\[
\boxed{
\hat{F}(y \mid X = x) = \sum_{i=1}^{n} w_i(x)\,\mathbb{1}_{\{Y_i \le y\}}
}
\]

O quantil condicional de ordem \(\tau\) obtém-se por inversão generalizada desta FDA empírica ponderada:

\[
\boxed{
\hat{Q}_\tau(x) = \inf\left\{ y \in \mathbb{R} : \hat{F}(y \mid X = x) \ge \tau \right\}
}
\]

Assim, a previsão de \(\hat{q}_{0.1}(x)\), \(\hat{q}_{0.5}(x)\) e \(\hat{q}_{0.9}(x)\) decorre da mesma distribuição condicional estimada, sem necessitar de três otimizações separadas.

## 3. Propriedades teóricas, vantagens e limitações

**Consistência estatística:** sob condições regulares sobre o crescimento das árvores (fração mínima de observações por folha e diminuição da dimensão das folhas com \(n\)) e continuidade/monotonicidade da distribuição condicional, Meinshausen demonstra que \(\hat{F}(y \mid X = x)\) converge em probabilidade uniformemente para \(F(y \mid X = x)\), garantindo consistência dos estimadores de quantis \(\hat{Q}_\tau(x)\).

**Principais vantagens:**

- **Treino único para múltiplos quantis:** ajustada uma única floresta, é possível extrair simultaneamente qualquer conjunto de quantis \(\tau\) (ex.: 0.1, 0.5 e 0.9).
- **Ausência estrutural de cruzamento:** como todos os quantis derivam da mesma FDA não decrescente \(\hat{F}(y \mid X = x)\), verifica-se sempre \(\hat{Q}_{\tau_1}(x) \le \hat{Q}_{\tau_2}(x)\) para \(\tau_1 < \tau_2\) (**0,0% de cruzamento**).
- **Adaptatividade e não linearidade:** herda a capacidade das Random Forests para captar interações de ordem elevada e heteroscedasticidade local.

**Principais limitações:**

- **Divisões guiadas por variância (MSE):** na formulação original, as árvores continuam a ser construídas minimizando o erro quadrático médio nas folhas, não a Pinball Loss diretamente. Em regiões onde duas subpopulações têm a mesma média mas dispersões diferentes, as divisões podem ser subótimas para as caudas.
- **Suporte restrito ao treino:** as estimativas pertencem sempre ao conjunto de valores \(Y_i\) observados no treino, não permitindo extrapolação para fora do intervalo observado.
- **Custo computacional e de memória:** ao contrário da floresta clássica, é necessário mapear folhas para as observações de treino e acumular os pesos na inferência. Uma implementação densa ingénua (\(n_{\text{test}} \times n_{\text{train}}\)) torna-se dispendiosa para datasets maiores como o *California Housing*.
- **Tendência conservadora em certos regimes:** dependendo da profundidade das árvores e do tamanho das folhas, a mistura de observações vizinhas pode produzir intervalos mais largos e sobre-cobertura (como observado no *California Housing*).

## 4. Ligação à implementação neste projeto (`src/models.py`)

No presente projeto, não confundimos *Quantile Regression Forests* com *Gradient Boosting* quantílico: tratamos as duas abordagens como famílias distintas e comparáveis. A nossa implementação de referência encontra-se na classe `QuantileRandomForestRegressor` em `src/models.py` (integrada na família `qrf`, em paralelo com `RandomForestRegressor` para `squared_error`):

1. **Ordenação prévia do alvo no treino (`fit`):** as amostras de treino são ordenadas por ordem crescente de `y` (com `mergesort`) antes do ajuste de `RandomForestRegressor(criterion="squared_error")`, garantindo que as colunas da matriz de pesos coincidem exatamente com a ordem necessária para calcular a FDA acumulada.
2. **Matriz esparsa CSR de pesos por folha (`_leaf_weights_`):** em vez de armazenar os pesos de todas as combinações de pares de treino, cada folha recebe uma linha esparsa em `scipy.sparse.csr_matrix` com entradas \(1 / (k \cdot \#\{\text{amostras na folha}\})\), usando um vetor de mapeamento por árvore (`_leaf_lookup_`). Esta representação reduz drasticamente o consumo de memória e acelera a inferência.
3. **Inferência simultânea em blocos (`predict_quantiles`):** as previsões de teste são processadas em blocos (`chunk_size=256`). Para cada bloco, calcula-se o produto matricial esparso `q_chunk @ leaf_weights`, obtém-se a FDA acumulada com `np.cumsum` e invertem-se os quantis \(\tau \in \{0.1, 0.5, 0.9\}\) via `np.searchsorted(..., side="left")`.
4. **Afinação coerente e eficiente (`src/tuning.py`):** a função `_tune_qrf_quantiles` treina uma única QRF por fold e por combinação de hiperparâmetros, prevê os três quantis em simultâneo e seleciona os melhores hiperparâmetros minimizando a Pinball Loss média em validação cruzada (5 folds).
5. **Resultados empíricos observados:** confirmando a propriedade teórica da FDA partilhada, a QRF registou **0,00% de cruzamento de quantis** nos três datasets (contrastando com 12,99%–18,18% no `GBR`/`HistGBR` em *Concrete* e *Energy*). Em *Concrete Strength*, obteve a melhor Pinball Loss em \(\tau = 0.1\) (0,8159 MPa) e cobertura próxima do nominal (`PICP = 82,5%`, `MPIW = 13,27 MPa`). Em *Energy Efficiency*, alcançou a melhor perda em \(\tau = 0.9\) (0,0692 kWh/m²), mas com sub-cobertura (`PICP = 68,2%`, `MPIW = 0,81 kWh/m²`). Em *California Housing*, apresentou sobre-cobertura (`PICP = 87,8%`, `MPIW = 1,20 × $100k`) e uma Pinball Loss média muito competitiva (0,1015), atrás apenas do `HistGradientBoosting` (0,0988).
