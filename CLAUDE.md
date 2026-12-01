# Projeto: pré-treino humano vs ImageNet em cardiomegalia canina
Artigo da disciplina Tecnologias Digitais Emergentes (UFAL). Pergunta: o pré-treino em
radiografias de tórax humanas (CheXpert) supera o ImageNet para detectar cardiomegalia
canina quando há poucos dados veterinários rotulados?

## Regras
- Ambiente: WSL2/Ubuntu, venv em .venv (`source .venv/bin/activate`).
- Scripts numerados em scripts/, lógica em src/, parâmetros em configs/experimento.yaml.
  Nenhum número de experimento fixo no código.
- Uma linha por treino em results/runs.csv. Nunca sobrescrever resultados, só acrescentar.
- Fixar sementes (random, numpy, torch) e registrar o commit do git em cada execução.
- O conjunto de teste nunca escolhe hiperparâmetros, parada antecipada ou limiar de decisão:
  isso só com a validação.
- Não commitar plans/, data/ (exceto splits.csv e ordem_treino.csv), checkpoints/ nem .venv. Só commitar quando o usuário pedir.
- Antes de treinos longos, rodar o teste de fumaça (`04_e3_finetune.py --fumaca`, semente 0,
  5% e 100%) e informar o tempo total estimado.
- Treinos longos rodam em tmux, com log em results/logs/.
- Ao explicar algo ao usuário, definir termos técnicos entre parênteses (ele é leigo em pesquisa).

## Desenho experimental (fonte: artigo, Seção IV; se divergir, vale o artigo)
- Dados: DogHeart (Zenodo, doi 10.5281/zenodo.24162813), 1.600 imagens rotuladas; excluir as 80
  com nome id_VHS_flag (ids 1 a 80, regex em configs) e usar as 1.520 restantes. Ver docs/dados.md.
  Tarefa binária: large (cardiomegalia) contra normal + small.
- Divisão estratificada com semente fixa: 20% teste, 10% do restante validação, resto treino.
  Frações aninhadas do treino: 5, 10, 25, 50 e 100%.
- Modelos, ambos DenseNet121 com a camada final trocada por 1 saída:
  (A) torchxrayvision densenet121-res224-chex (1 canal, normalização de -1024 a 1024);
  (B) torchvision IMAGENET1K_V1 (3 canais, normalização padrão do ImageNet).
- Experimentos: E1 zero-shot (só o modelo A, saída Cardiomegaly); E2 sonda linear
  (rede congelada + regressão logística); E3 ajuste fino completo (AdamW, lr 1e-4, orçamento de até
  2.070 passos = 30 épocas com 100% do treino, igual em todas as frações; validação a cada 69
  passos, parada após 7 avaliações sem melhora na AUC de validação).
- 5 sementes por configuração. Métrica principal: AUC no teste. IC 95% por bootstrap;
  comparar inicializações com DeLong (mesma fração) e Wilcoxon (entre sementes).
- Sem espelhamento horizontal no aumento de dados (inverte a orientação da radiografia).
