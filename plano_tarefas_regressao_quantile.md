# Plano de execução — Comparação de perdas de regressão quantílica e MSE

## Objetivo do projeto

Implementar e avaliar modelos **Gradient Boosting Regressor** com diferentes funções de perda — `squared_error` e `quantile` para \(\alpha \in \{0.1, 0.5, 0.9\}\) — em três conjuntos de dados de regressão. O objetivo é perceber em que condições a regressão quantílica oferece vantagens relativamente à previsão da média por MSE e avaliar a qualidade dos intervalos de previsão centrais de 80%, construídos com os quantis 0.1 e 0.9.

Este plano transforma a proposta num fluxo de trabalho executável. Os passos seguem a metodologia indicada na proposta; as decisões práticas adicionais estão identificadas como recomendações.

---

# 1. Preparação do projeto

## 1.1. Definir a organização do trabalho
- [X] Fazer uma reunião inicial do grupo e confirmar que todos compreendem:
  - [X] A diferença entre prever a média condicional (MSE) e prever quantis condicionais (pinball loss).
  - [X] O significado dos quantis 0.1, 0.5 e 0.9.
  - [X] O significado de cobertura e largura de um intervalo de previsão.
- [X] Dividir responsabilidades iniciais:
  - [X] Responsável pela recolha e inspeção dos datasets.
  - [X] Responsável pela implementação do pipeline de treino e validação.
  - [X] Responsável pelas métricas e visualizações.
  - [X] Todos revêm os resultados, a metodologia e o relatório.
- [X] Definir um calendário interno com datas para implementação, experiências, análise e relatório.
- [X] Criar um repositório Git e definir regras simples:
  - [X] Um ramo principal estável.
  - [X] Commits pequenos e descritivos.
  - [X] Não versionar ambientes virtuais, ficheiros temporários ou datasets que possam ser obtidos automaticamente.
  - [X] Incluir um `README.md` com instruções para instalar dependências e executar o projeto.

## 1.2. Criar a estrutura de diretórios
- [X] Criar uma estrutura semelhante à seguinte:

```text
quantile-regression-project/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── data.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   ├── experiments.py
│   └── plots.py
├── results/
│   ├── metrics/
│   └── figures/
├── report/
├── requirements.txt
└── README.md
```

- [ ] Definir a função de cada módulo:
  - `data.py`: carregar e identificar os datasets.
  - `preprocessing.py`: separar dados e ajustar transformações.
  - `models.py`: construir os modelos e respetivas configurações.
  - `evaluation.py`: implementar as métricas.
  - `experiments.py`: executar os treinos e guardar previsões/resultados.
  - `plots.py`: gerar gráficos a partir dos resultados guardados.
- [ ] Manter os notebooks para exploração e análise; colocar a implementação reutilizável em `src/`.

## 1.3. Preparar o ambiente Python
- [X] Confirmar a versão de Python a utilizar: **Python 3.11**, conforme a proposta.
- [X] Criar um ambiente virtual.
- [X] Instalar:
  - [X] NumPy.
  - [X] Pandas.
  - [X] scikit-learn.
  - [X] Matplotlib.
  - [X] Seaborn.
  - [X] Jupyter.
- [X] Registar as versões das bibliotecas em `requirements.txt` (idealmente com versões fixas, para permitir reproduzir os resultados).
- [X] Confirmar que o ambiente consegue importar todas as bibliotecas.
- [X] Registar no `README.md` os comandos necessários para configurar e executar o projeto.

---

# 2. Estudar e formalizar a metodologia

## 2.1. Compreender as funções de perda
- [ ] Registar a expressão da Pinball Loss para um quantil $(\tau)$:

  - [ ] $L_{\tau(y,\hat y)}=\max\left(\tau(y-\hat y),(\tau-1)(y-\hat y)\right)$

- [X] Confirmar a interpretação:
  - [X] $(\tau=0.1)$: estima o percentil condicional 10%.
  - [X] $(\tau=0.5)$: estima a mediana condicional.
  - [X] $(\tau=0.9)$: estima o percentil condicional 90%.
- [X] Registar que minimizar o erro quadrático conduz à estimativa da média condicional, enquanto minimizar a Pinball Loss conduz ao quantil condicional escolhido.
- [X] Perceber que a Pinball Loss é assimétrica: subestimar e sobrestimar têm custos diferentes, consoante o quantil \(\tau\).
- [X] Ler pelo menos a referência fundamental de Koenker e Bassett (1978).
- [ ] Consultar Meinshausen (2006) para enquadrar métodos de quantis baseados em árvores/ensembles. Não confundir Quantile Regression Forests com o Gradient Boosting que será implementado.

## 2.2. Fixar a matriz experimental
- [ ] Definir os quatro modelos a treinar em cada dataset:
  1. Gradient Boosting com `loss="squared_error"`.
  2. Gradient Boosting com `loss="quantile"` e `alpha=0.1`.
  3. Gradient Boosting com `loss="quantile"` e `alpha=0.5`.
  4. Gradient Boosting com `loss="quantile"` e `alpha=0.9`.
- [ ] Garantir que os três modelos quantílicos diferem apenas no quantil pretendido, mantendo a arquitetura e o protocolo comparáveis.
- [ ] Definir antecipadamente as métricas e os gráficos que serão produzidos, evitando escolher métricas depois de observar os resultados.
- [ ] Definir a unidade de análise: resultados por dataset e, depois, comparação entre datasets.

---

# 3. Obter e inspecionar os datasets

A proposta seleciona três datasets tabulares com alvos contínuos.

## 3.1. Concrete Compressive Strength (UCI)
- [ ] Obter o dataset Concrete Compressive Strength na fonte UCI.
- [ ] Guardar o ficheiro original em `data/raw/`.
- [ ] Consultar a documentação para identificar as colunas e unidades.
- [ ] Carregar os dados com Pandas.
- [ ] Confirmar as dimensões esperadas: aproximadamente **1030 amostras e 8 features**.
- [ ] Identificar como variável-alvo a resistência à compressão (`Concrete compressive strength`, em MPa).
- [ ] Separar as oito variáveis explicativas da variável-alvo.
- [ ] Verificar valores omissos, duplicados, tipos de dados e valores fora do intervalo plausível.
- [ ] Guardar um resumo descritivo: mínimo, máximo, média, desvio-padrão e quantis de cada variável.

## 3.2. Energy Efficiency (UCI)
- [ ] Obter o dataset Energy Efficiency na fonte UCI.
- [ ] Guardar o ficheiro original em `data/raw/`.
- [ ] Consultar a documentação e confirmar o significado das features e dos alvos.
- [ ] Carregar os dados com Pandas.
- [ ] Confirmar as dimensões esperadas: **768 amostras e 8 features**.
- [ ] Selecionar **Heating Load** como variável-alvo, conforme a proposta.
- [ ] Não utilizar Cooling Load como alvo principal deste estudo.
- [ ] Verificar valores omissos, duplicados, tipos de dados e distribuição das variáveis.
- [ ] Registar as unidades indicadas na documentação da fonte.

## 3.3. California Housing (scikit-learn)
- [ ] Obter o dataset através de `sklearn.datasets.fetch_california_housing`.
- [ ] Guardar os dados obtidos em `data/raw/` ou garantir que o carregamento é reproduzível.
- [ ] Confirmar as dimensões esperadas: **20 640 amostras e 8 features**.
- [ ] Utilizar `MedHouseVal` como variável-alvo.
- [ ] Registar que o alvo está expresso em centenas de milhares de dólares (unidade de $100k).
- [ ] Inspecionar a distribuição do alvo, incluindo a concentração de observações no limite superior.
- [ ] Registar explicitamente a limitação de censura/limite superior do alvo: esta característica pode afetar a interpretação do quantil 0.9 e dos intervalos.

## 3.4. Criar uma rotina comum de inspeção
- [ ] Implementar uma função que receba `X` e `y` e apresente:
  - [ ] Número de amostras e features.
  - [ ] Tipos de dados.
  - [ ] Número de valores omissos.
  - [ ] Número de linhas duplicadas.
  - [ ] Estatísticas descritivas.
  - [ ] Histograma do alvo.
  - [ ] Boxplot do alvo.
  - [ ] Matriz de correlação das features e do alvo.
- [ ] Executar a rotina nos três datasets.
- [ ] Guardar as tabelas e figuras em `results/`.
- [ ] Anotar diferenças relevantes entre datasets: dimensão, dispersão do alvo, assimetria, valores extremos e possíveis limitações.

---

# 4. Definir a divisão dos dados e o pré-processamento

## 4.1. Fazer a divisão treino/teste
- [ ] Para cada dataset, separar:
  - **80%** para treino.
  - **20%** para teste.
- [ ] Utilizar um `random_state` fixo e documentado.
- [ ] Guardar os índices ou garantir que a mesma divisão é reutilizada por todos os modelos do mesmo dataset.
- [ ] Não utilizar o conjunto de teste para escolher hiperparâmetros, selecionar modelos ou tomar decisões de pré-processamento.
- [ ] Confirmar que todos os modelos são avaliados exatamente nas mesmas observações de teste.

## 4.2. Implementar o pré-processamento
- [ ] Separar claramente as operações de treino e de teste.
- [ ] Ajustar o `StandardScaler` **exclusivamente aos dados de treino**.
- [ ] Aplicar ao conjunto de teste apenas a transformação já ajustada no treino.
- [ ] Evitar qualquer operação que utilize estatísticas do conjunto de teste durante o treino.
- [ ] Implementar o pré-processamento com `Pipeline`/`ColumnTransformer` quando adequado, para reduzir o risco de data leakage durante a validação cruzada.
- [ ] Documentar que o Gradient Boosting baseado em árvores normalmente não necessita de normalização/standardização. Ainda assim, como a proposta especifica standard scaling, manter o procedimento no protocolo principal e, se houver tempo, testar sem scaling como experiência complementar. Não misturar os resultados dessa experiência com os resultados principais.

## 4.3. Validar o pipeline
- [ ] Confirmar que o número de amostras de treino e teste corresponde à divisão 80/20.
- [ ] Confirmar que `X_train` e `X_test` têm as mesmas colunas e a mesma ordem.
- [ ] Confirmar que o scaler foi ajustado apenas com `X_train`.
- [ ] Confirmar que não existem valores omissos ou tipos incompatíveis que impeçam o treino.
- [ ] Guardar a configuração da divisão e do pré-processamento para permitir reproduzir as experiências.

---

# 5. Implementar os modelos

## 5.1. Criar uma função de construção de modelos
- [ ] Implementar uma função que receba o tipo de perda e os hiperparâmetros.
- [ ] Para o modelo de referência, construir `GradientBoostingRegressor(loss="squared_error", ...)`.
- [ ] Para os modelos quantílicos, construir:
  - `GradientBoostingRegressor(loss="quantile", alpha=0.1, ...)`.
  - `GradientBoostingRegressor(loss="quantile", alpha=0.5, ...)`.
  - `GradientBoostingRegressor(loss="quantile", alpha=0.9, ...)`.
- [ ] Confirmar na documentação da versão instalada do scikit-learn que os parâmetros e valores de `loss` são suportados.
- [ ] Utilizar o mesmo conjunto de hiperparâmetros estruturais nos quatro modelos, salvo se a validação cruzada justificar uma configuração diferente.
- [ ] Fixar `random_state` nos estimadores para reduzir variação entre execuções.

## 5.2. Definir os hiperparâmetros a testar
- [ ] Escolher um espaço de pesquisa pequeno e justificável, adequado ao tempo disponível.
- [ ] Considerar, pelo menos:
  - `n_estimators`: número de árvores.
  - `learning_rate`: contribuição de cada árvore.
  - `max_depth` ou `max_leaf_nodes`: complexidade das árvores.
  - `min_samples_leaf`: número mínimo de amostras por folha.
  - `subsample`: fração de amostras usada em cada etapa, se aplicável.
- [ ] Registar os valores candidatos antes de executar a pesquisa.
- [ ] Evitar um espaço de pesquisa excessivamente grande, sobretudo nos datasets pequenos.

## 5.3. Implementar a validação cruzada e a afinação
- [ ] Escolher um esquema de validação cruzada adequado à regressão, por exemplo `KFold` com embaralhamento e `random_state` fixo.
- [ ] Definir o número de folds e utilizá-lo consistentemente.
- [ ] Fazer a afinação exclusivamente com os dados de treino.
- [ ] Escolher o critério de seleção de hiperparâmetros de forma coerente com cada objetivo:
  - [ ] Para `squared_error`, utilizar um critério baseado no erro quadrático.
  - [ ] Para cada modelo quantílico, utilizar a Pinball Loss do quantil correspondente.
- [ ] Não selecionar os hiperparâmetros de um modelo quantílico com base apenas no MSE, pois isso não corresponde diretamente à função de perda que o modelo otimiza.
- [ ] Garantir que o pré-processamento é ajustado dentro de cada fold, através de um pipeline, para evitar data leakage.
- [ ] Guardar os melhores hiperparâmetros e os resultados da validação cruzada de cada modelo.
- [ ] Se o tempo for limitado, reduzir o espaço de pesquisa, mas manter a separação entre treino, validação e teste.

## 5.4. Treinar os modelos finais
- [ ] Para cada dataset, treinar os quatro modelos com os melhores hiperparâmetros obtidos.
- [ ] Utilizar todo o conjunto de treino disponível para o ajuste final.
- [ ] Gerar previsões para todas as amostras do conjunto de teste.
- [ ] Guardar as previsões, os valores reais e a identificação do dataset/modelo.
- [ ] Confirmar que cada modelo produziu exatamente uma previsão por amostra de teste.

---

# 6. Implementar as métricas de avaliação

Todas as métricas principais devem ser calculadas no conjunto de teste, que não participou na afinação dos modelos.

## 6.1. RMSE — Root Mean Squared Error
- [ ] Implementar ou utilizar `mean_squared_error` e calcular a raiz quadrada.
- [ ] Aplicar a métrica às previsões do modelo MSE e às previsões do modelo quantílico \(\tau=0.5\).
- [ ] Registar a unidade original do alvo.
- [ ] Interpretar o RMSE como uma métrica que penaliza mais fortemente erros absolutos elevados.

\[
RMSE=\sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2}
\]

## 6.2. MAE — Mean Absolute Error
- [ ] Implementar ou utilizar `mean_absolute_error`.
- [ ] Calcular a métrica para o modelo MSE e para o modelo quantílico \(\tau=0.5\).
- [ ] Registar a unidade original do alvo.
- [ ] Comparar RMSE e MAE para perceber se existem erros extremos com influência significativa.

\[
MAE=\frac{1}{n}\sum_{i=1}^{n}|y_i-\hat y_i|
\]

## 6.3. Pinball Loss
- [ ] Implementar uma função genérica que receba `y_true`, `y_pred` e \(\tau\).
- [ ] Calcular a Pinball Loss para \(\tau=0.1\), \(0.5\) e \(0.9\).
- [ ] Comparar os resultados dos modelos quantílicos no quantil correspondente.
- [ ] Se for útil para análise, calcular também a Pinball Loss de cada previsão noutros níveis de quantil, deixando claro que o modelo não foi treinado para esse nível.
- [ ] Verificar a implementação com exemplos simples em que a previsão fica acima e abaixo do valor real.

\[
L_\tau(y,\hat y)=
\max\left(\tau(y-\hat y),(\tau-1)(y-\hat y)\right)
\]

## 6.4. PICP — Prediction Interval Coverage Probability
- [ ] Construir, para cada amostra de teste, o intervalo:
  \[
  [\hat q_{0.1}(x_i),\hat q_{0.9}(x_i)]
  \]
- [ ] Contar as amostras cujo valor real está dentro do intervalo.
- [ ] Calcular a proporção de observações cobertas:

\[
PICP=\frac{1}{n}\sum_{i=1}^{n}
\mathbb{1}\left[\hat q_{0.1}(x_i)\leq y_i\leq\hat q_{0.9}(x_i)\right]
\]

- [ ] Apresentar o resultado em percentagem.
- [ ] Comparar o valor obtido com a cobertura nominal de **80%**.
- [ ] Não interpretar uma cobertura próxima de 80% como prova suficiente de qualidade: um intervalo excessivamente largo também pode atingir cobertura elevada.

## 6.5. MPIW — Mean Prediction Interval Width
- [ ] Para cada amostra, calcular a largura do intervalo:
  \[
  w_i=\hat q_{0.9}(x_i)-\hat q_{0.1}(x_i)
  \]
- [ ] Calcular a largura média:

\[
MPIW=\frac{1}{n}\sum_{i=1}^{n}
\left(\hat q_{0.9}(x_i)-\hat q_{0.1}(x_i)\right)
\]

- [ ] Registar a unidade original do alvo.
- [ ] Interpretar MPIW em conjunto com PICP: interessa obter intervalos estreitos sem perder a cobertura pretendida.
- [ ] Verificar se existem larguras negativas, o que pode indicar cruzamento dos quantis.

## 6.6. Tratar o cruzamento de quantis
- [ ] Verificar, para cada amostra, se \(\hat q_{0.1}(x_i)\leq\hat q_{0.9}(x_i)\).
- [ ] Contar e reportar os casos em que o quantil 0.1 excede o quantil 0.9.
- [ ] Não corrigir silenciosamente as previsões antes de calcular as métricas.
- [ ] Se decidirem aplicar uma correção (por exemplo, ordenar os dois limites), definir essa regra antecipadamente, explicar no relatório e apresentar, idealmente, resultados antes e depois da correção.
- [ ] Discutir o cruzamento como uma limitação possível da estimação independente dos quantis.

---

# 7. Executar as experiências de forma sistemática

## 7.1. Executar o pipeline por dataset
- [ ] Executar o pipeline completo para Concrete Compressive Strength.
- [ ] Confirmar que os quatro modelos foram afinados e treinados.
- [ ] Calcular e guardar todas as métricas.
- [ ] Repetir o processo para Energy Efficiency, utilizando Heating Load.
- [ ] Repetir o processo para California Housing.
- [ ] Confirmar que as divisões treino/teste e os critérios de avaliação são consistentes entre modelos dentro de cada dataset.

## 7.2. Guardar resultados de forma estruturada
- [ ] Criar uma tabela de métricas com, pelo menos:
  - Dataset.
  - Tipo de modelo/perda.
  - Quantil \(\alpha\), quando aplicável.
  - Hiperparâmetros selecionados.
  - RMSE.
  - MAE.
  - Pinball Loss.
  - PICP, para o intervalo 0.1–0.9.
  - MPIW, para o intervalo 0.1–0.9.
  - Percentagem de cruzamento dos quantis.
- [ ] Guardar a tabela em CSV em `results/metrics/`.
- [ ] Guardar também as previsões individuais, para permitir refazer gráficos e análises sem voltar a treinar.
- [ ] Guardar configurações, seeds e versões das bibliotecas usadas em cada execução.
- [ ] Confirmar que uma execução repetida com a mesma configuração produz resultados consistentes.

---

# 8. Criar visualizações

## 8.1. Distribuição dos alvos
- [ ] Criar um histograma do alvo para cada dataset.
- [ ] Assinalar assimetria, dispersão, concentração em limites e possíveis valores extremos.
- [ ] Utilizar estas figuras para contextualizar as diferenças de desempenho entre datasets.

## 8.2. Comparação de erros pontuais
- [ ] Criar gráficos de barras de RMSE para MSE vs. quantil 0.5.
- [ ] Criar gráficos de barras de MAE para MSE vs. quantil 0.5.
- [ ] Separar os datasets ou utilizar uma organização visual que permita comparar sem misturar escalas incompatíveis.
- [ ] Identificar explicitamente que MSE estima a média condicional e \(\tau=0.5\) estima a mediana condicional.

## 8.3. Comparação da Pinball Loss
- [ ] Criar gráficos que comparem a Pinball Loss para os três quantis.
- [ ] Identificar o quantil e o dataset em cada resultado.
- [ ] Evitar comparar diretamente magnitudes de datasets com escalas de alvo muito diferentes sem explicar essa limitação.

## 8.4. Visualizar intervalos de previsão
- [ ] Para cada dataset, selecionar um subconjunto representativo de observações de teste.
- [ ] Ordenar as observações por valor real ou por uma feature relevante, conforme o gráfico.
- [ ] Representar o valor real e a banda entre \(\hat q_{0.1}\) e \(\hat q_{0.9}\).
- [ ] Distinguir observações cobertas e não cobertas pelo intervalo.
- [ ] Incluir rótulos, unidades e legenda.
- [ ] Não escolher apenas exemplos em que os intervalos funcionam bem; documentar o critério de seleção.

## 8.5. Visualizar cobertura e largura
- [ ] Criar um gráfico de PICP por dataset, com uma linha de referência em 80%.
- [ ] Criar um gráfico de MPIW por dataset.
- [ ] Analisar PICP e MPIW em conjunto.
- [ ] Se houver tempo, estudar a relação entre largura do intervalo e valor previsto, para perceber se a incerteza estimada varia com as features ou com a região do alvo.

---

# 9. Analisar e discutir os resultados

## 9.1. Comparar MSE e mediana condicional
- [ ] Comparar RMSE e MAE do modelo MSE com os do modelo \(\tau=0.5\).
- [ ] Verificar se a mediana apresenta vantagens em datasets com assimetria ou valores extremos.
- [ ] Evitar afirmar que a mediana é sempre melhor: a conclusão deve depender dos resultados medidos.

## 9.2. Avaliar a calibração dos quantis
- [ ] Para o quantil 0.1, verificar a fração de valores reais abaixo da previsão \(\hat q_{0.1}\).
- [ ] Para o quantil 0.9, verificar a fração de valores reais abaixo da previsão \(\hat q_{0.9}\).
- [ ] Comparar essas frações com os níveis nominais de 10% e 90%.
- [ ] Utilizar esta análise como complemento à Pinball Loss e à cobertura do intervalo.

## 9.3. Avaliar os intervalos de 80%
- [ ] Comparar PICP com 80%.
- [ ] Comparar MPIW entre datasets.
- [ ] Identificar se uma cobertura inferior a 80% indica intervalos demasiado estreitos ou falta de calibração.
- [ ] Identificar se uma cobertura muito superior a 80% é acompanhada por intervalos desnecessariamente largos.
- [ ] Discutir o compromisso entre cobertura e largura.
- [ ] No California Housing, relacionar os resultados com o limite superior/censura do alvo.

## 9.4. Comparar os três datasets
- [ ] Organizar os resultados numa tabela-resumo.
- [ ] Relacionar diferenças de desempenho com:
  - [ ] Dimensão do dataset.
  - [ ] Distribuição e dispersão do alvo.
  - [ ] Não linearidade das relações.
  - [ ] Presença de valores extremos.
  - [ ] Limitações específicas do dataset.
- [ ] Distinguir observações suportadas pelos resultados de hipóteses explicativas.
- [ ] Responder explicitamente à pergunta de investigação: em que condições a regressão quantílica oferece vantagens relativamente ao MSE?

---

# 10. Verificações de qualidade e reprodutibilidade

- [ ] Confirmar que o conjunto de teste nunca foi usado na afinação dos modelos.
- [ ] Confirmar que o scaler foi ajustado apenas com dados de treino em cada fold e no treino final.
- [ ] Confirmar que todos os modelos de um dataset usam a mesma divisão treino/teste.
- [ ] Confirmar que as métricas são calculadas sobre as mesmas observações.
- [ ] Testar as funções de métricas com pequenos exemplos calculados manualmente.
- [ ] Verificar se as previsões e métricas não contêm `NaN` ou valores infinitos.
- [ ] Verificar a existência de cruzamento de quantis.
- [ ] Confirmar que os resultados guardados correspondem à configuração documentada.
- [ ] Executar o projeto desde o início, seguindo apenas as instruções do `README.md`.
- [ ] Garantir que os gráficos podem ser regenerados a partir dos resultados guardados, sem voltar a treinar os modelos.

---

# 11. Preparar o relatório e a apresentação

## 11.1. Estruturar o relatório
- [ ] **Introdução**
  - [ ] Contextualizar regressão, MSE e regressão quantílica.
  - [ ] Apresentar a motivação e a pergunta de investigação.
- [ ] **Fundamentação teórica**
  - [ ] Explicar média condicional, quantis condicionais e Pinball Loss.
  - [ ] Apresentar as expressões matemáticas utilizadas.
  - [ ] Referenciar Koenker e Bassett (1978) e Meinshausen (2006).
- [ ] **Datasets**
  - [ ] Descrever origem, dimensão, features e variável-alvo.
  - [ ] Mostrar estatísticas e distribuições relevantes.
- [ ] **Metodologia**
  - [ ] Descrever divisão 80/20, seeds e pré-processamento.
  - [ ] Explicar Gradient Boosting, perdas e quantis utilizados.
  - [ ] Descrever a validação cruzada e a afinação de hiperparâmetros.
  - [ ] Definir RMSE, MAE, Pinball Loss, PICP e MPIW.
- [ ] **Resultados**
  - [ ] Apresentar tabelas e gráficos por dataset.
  - [ ] Comparar MSE com o quantil 0.5.
  - [ ] Apresentar calibração dos quantis e desempenho dos intervalos.
- [ ] **Discussão**
  - [ ] Interpretar os resultados e as diferenças entre datasets.
  - [ ] Discutir limitações, incluindo cruzamento de quantis e censura no California Housing.
- [ ] **Conclusão**
  - [ ] Responder à pergunta de investigação.
  - [ ] Resumir quando a regressão quantílica foi vantajosa e quais as limitações observadas.
- [ ] **Referências**
  - [ ] Incluir as fontes dos datasets, documentação técnica e artigos científicos.

## 11.2. Rever o relatório
- [ ] Confirmar que todas as afirmações quantitativas correspondem aos resultados guardados.
- [ ] Confirmar unidades, nomes dos alvos e notação dos quantis.
- [ ] Garantir que todos os gráficos têm título, eixos, unidades e legenda.
- [ ] Explicar resultados inesperados, em vez de os omitir.
- [ ] Distinguir claramente resultados experimentais de interpretações.
- [ ] Confirmar que o código necessário para reproduzir os resultados está no repositório.

## 11.3. Preparar a apresentação
- [ ] Apresentar a pergunta de investigação e a motivação.
- [ ] Explicar visualmente a diferença entre MSE e Pinball Loss.
- [ ] Mostrar os três datasets e justificar a sua escolha.
- [ ] Explicar o protocolo experimental.
- [ ] Mostrar os resultados principais, dando prioridade à comparação MSE/mediana e à avaliação dos intervalos.
- [ ] Apresentar as conclusões e limitações.
- [ ] Preparar respostas para perguntas sobre calibração, largura dos intervalos, validação cruzada, data leakage e censura do California Housing.

---

# 12. Critérios de conclusão do projeto

O projeto pode ser considerado concluído quando:

- [ ] Os três datasets estão carregados e documentados.
- [ ] Os quatro modelos foram treinados em cada dataset.
- [ ] A afinação foi feita apenas com os dados de treino, através de validação cruzada.
- [ ] As métricas RMSE, MAE, Pinball Loss, PICP e MPIW foram calculadas e verificadas.
- [ ] O cruzamento dos quantis foi analisado.
- [ ] Existem tabelas e visualizações que permitem comparar os resultados.
- [ ] A análise responde à pergunta de investigação com base nos resultados.
- [ ] O relatório e a apresentação estão completos.
- [ ] Outra pessoa consegue reproduzir as experiências seguindo o `README.md`.

---

## Notas metodológicas importantes

1. **MSE e MAE não medem exatamente o mesmo objetivo.** O modelo `squared_error` é treinado para estimar a média condicional; o modelo quantílico com \(\alpha=0.5\) estima a mediana condicional. Compará-los com RMSE e MAE é útil, mas a interpretação deve respeitar essa diferença.
2. **A Pinball Loss deve ser avaliada no quantil correspondente.** O modelo \(\alpha=0.1\) deve ser avaliado principalmente com \(\tau=0.1\), e analogamente para os restantes quantis.
3. **PICP e MPIW devem ser interpretados em conjunto.** Cobertura elevada, por si só, não significa que os intervalos sejam bons; podem ser demasiado largos.
4. **A validação cruzada tem de respeitar o pré-processamento.** O scaler deve ser ajustado dentro de cada fold, não antes da validação cruzada.
5. **O California Housing tem um limite superior no alvo.** Este aspeto pode condicionar as previsões do quantil superior e deve ser considerado na discussão.
6. **O Gradient Boosting de árvores não exige, em geral, standard scaling.** A proposta inclui essa etapa; mantê-la no protocolo principal permite seguir a metodologia proposta, mas uma comparação adicional sem scaling pode ajudar a verificar se faz diferença.
7. **A proposta não fixa os hiperparâmetros, o número de folds nem o espaço de pesquisa.** O grupo deve escolher esses valores, justificá-los e documentá-los antes de analisar os resultados do teste.
