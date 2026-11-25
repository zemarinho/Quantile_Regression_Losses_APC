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

O objetivo consiste em encontrar a previsão$ $(\hat{y})$ que minimiza o erro quadrático esperado, condicionado às variáveis de entrada $(X=x):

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