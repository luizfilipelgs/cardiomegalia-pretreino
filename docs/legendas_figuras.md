# Legendas das figuras de resultado

Texto sugerido para as legendas (captions) do artigo. As figuras estão em `results/figures/`
(PDF para o LaTeX, PNG para pré-visualização) e são geradas por `scripts/05_analysis.py`.
A numeração supõe que as figuras do método (desenho, exemplos e pré-processamento) são as Figs. 1 a 3.

Todas as figuras usam o conjunto de teste (304 imagens: 131 com cardiomegalia e 173 sem).

## Fig. 4 — `curva_eficiencia`

Eficiência de dados no ajuste fino completo (E3). (a) AUC no teste em função da fração do
conjunto de treino usada. O eixo horizontal está em escala logarítmica e mostra a fração e o
número de imagens. Os pontos claros são as 5 sementes de cada configuração (sementes com AUC muito
próximas podem se sobrepor), e os marcadores ligados são a média das sementes. Os dois grupos foram
levemente deslocados na horizontal para não se cobrirem. A linha pontilhada marca a AUC média do
ImageNet com 100% do treino. (b) Diferença entre as AUCs médias (humana menos ImageNet), com
intervalo de confiança de 95% obtido por bootstrap estratificado do conjunto de teste
(2.000 reamostras). Valores abaixo de zero favorecem o ImageNet.

## Fig. 5 — `curvas_roc`

Curvas ROC no teste com 5% e 100% do treino. Para o E3, cada curva é a média vertical das curvas
das 5 sementes, e a AUC indicada é a média das AUCs das sementes. A curva E1 (modelo humano sem
adaptação, saída Cardiomegaly) não depende da fração de treino e aparece nos dois painéis como
referência. A diagonal cinza corresponde a um classificador aleatório.

## Fig. 6 — `matriz_confusao`

Matrizes de confusão no teste com 5% e 100% do treino, para cada inicialização. O limiar de
decisão de cada semente foi escolhido na validação pelo índice de Youden (máximo de
sensibilidade + especificidade − 1). Os valores são a média das 5 sementes, por isso podem ser
fracionários. Entre parênteses está a porcentagem de cada linha: na linha "Com", o acerto é a
sensibilidade; na linha "Sem", o acerto é a especificidade. "Sem cardiomegalia" reúne as
classes normal e pequeno do DogHeart.

## Fig. 7 — `distribuicao_notas`

Distribuição da probabilidade prevista no teste, separada pela classe real, para o E1 (modelo
humano sem adaptação, em cinza) e o E2 (sonda linear sobre a rede congelada, nas cores de cada
inicialização). A linha horizontal preta marca a mediana. Quanto menos os dois violinos de um
painel se sobrepõem, melhor o modelo separa as classes.

## Fig. 8 — `curvas_treino`

AUC na validação ao longo do ajuste fino (E3) com 5% e 100% do treino, uma linha por semente.
A validação foi feita a cada 69 passos. As linhas terminam em passos diferentes por causa da
parada antecipada (7 avaliações seguidas sem melhora). O eixo horizontal vai até o orçamento
máximo de 2.070 passos. O marcador indica o melhor passo de cada semente, cujo checkpoint foi
avaliado no teste.
