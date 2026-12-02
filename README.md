# cardiomegalia-pretreino

Pré-treino em radiografias de tórax humanas (CheXpert) contra pré-treino no ImageNet para detectar cardiomegalia em radiografias laterais de cães, com poucas imagens veterinárias rotuladas (dataset DogHeart).

**Pergunta:** com poucos exames veterinários rotulados, uma DenseNet121 pré-treinada em radiografias humanas aprende a detectar cardiomegalia canina melhor que a mesma rede pré-treinada no ImageNet?

## Resultados

Tarefa binária: `large` (cardiomegalia) contra `normal` + `small`. Métrica: AUC no conjunto de teste (304 imagens), com IC 95% por bootstrap estratificado (2.000 reamostras).

**E1 e E2** (`results/analise/tabela_I.md`)

| Experimento | Inicialização | AUC teste | IC 95% |
| --- | --- | --- | --- |
| E1 · modelo humano sem adaptação | Humana (CheXpert) | 0,520 | 0,458 a 0,586 |
| E2 · sonda linear (rede congelada) | Humana (CheXpert) | 0,782 | 0,730 a 0,830 |
| E2 · sonda linear (rede congelada) | ImageNet | 0,796 | 0,746 a 0,842 |

**E3: ajuste fino completo por fração do treino**, média ± desvio de 5 sementes (`results/analise/tabela_II.md`)

| Fração (imagens) | Humana | ImageNet | Diferença [IC 95%] |
| --- | --- | --- | --- |
| 5% (55) | 0,724 ± 0,054 | 0,770 ± 0,032 | −0,046 [−0,071; −0,019] |
| 10% (109) | 0,768 ± 0,022 | 0,822 ± 0,035 | −0,054 [−0,082; −0,027] |
| 25% (274) | 0,813 ± 0,035 | 0,837 ± 0,015 | −0,024 [−0,052; 0,005] |
| 50% (547) | 0,842 ± 0,015 | 0,852 ± 0,014 | −0,010 [−0,034; 0,016] |
| 100% (1.094) | 0,880 ± 0,009 | 0,885 ± 0,016 | −0,005 [−0,030; 0,019] |

O modelo humano, sem adaptação, fica no nível do acaso. Com 5% e 10% do treino, o pré-treino no ImageNet supera o humano (IC da diferença abaixo de zero); a partir de 25%, não há diferença detectável. O teste de Wilcoxon, os p de DeLong por semente e o número-resumo estão em `results/analise/`.

![Curva de eficiência de dados](results/figures/curva_eficiencia.png)

## Dados

- **DogHeart** (Li e Zhang, 2024), Zenodo, DOI [10.5281/zenodo.24162813](https://zenodo.org/records/24162813), licença CC BY 4.0. Usa-se o `Dog_Heart.zip` (classificação).
- As imagens não estão no repositório. Baixe o zip e extraia em `data/raw/`:

```bash
mkdir -p data/raw
wget -O data/raw/Dog_Heart.zip "https://zenodo.org/records/24162813/files/Dog_Heart.zip?download=1"
md5sum data/raw/Dog_Heart.zip   # esperado: 98e4592456f3d093e788e9fd083a0882
cd data/raw && unzip -q Dog_Heart.zip -x '__MACOSX/*' '*.DS_Store' && cd ../..
```

- **Limpeza:** das 1.600 imagens rotuladas (`Train` e `Valid`), são excluídas as 80 com nome no padrão `<id>_<valor>_<flag>` (ids 1 a 80), que têm medidas do VHS desenhadas sobre a imagem. Restam 1.520. O critério, a lista e as limitações (não foi feita deduplicação) estão em [`docs/dados.md`](docs/dados.md).
- **Divisão:** `Train` e `Valid` originais são juntados e redivididos de forma estratificada, com semente fixa: 304 teste, 122 validação e 1.094 treino (`data/processed/splits.csv`). O `Test` original não tem rótulo público e não é usado.

## Ambiente

Testado em Ubuntu (WSL2) com Python 3.12, NVIDIA RTX 1000 Ada (6 GB) e driver com CUDA 13.0.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

O `requirements.txt` aponta para o índice `cu130` do PyTorch. Com outro driver, instale antes o `torch` e o `torchvision` pelo comando de [pytorch.org](https://pytorch.org/get-started/locally/).

## Como reproduzir

Os scripts rodam a partir da raiz do repositório, em ordem. Todos os parâmetros estão em [`configs/experimento.yaml`](configs/experimento.yaml).

| Script | O que faz | Tempo aproximado |
| --- | --- | --- |
| `scripts/00_check_gpu.py` | Confere a GPU e baixa os pesos dos dois modelos | 1 a 5 min (uma vez) |
| `scripts/01_prepare_split.py` | Aplica a exclusão, divide os conjuntos, sorteia a ordem do treino por semente e gera o cache 224 × 224 | menos de 1 min |
| `scripts/02_e1_zero_shot.py` | E1: modelo humano sem adaptação (saída `Cardiomegaly`) | segundos |
| `scripts/03_e2_linear_probe.py` | E2: características congeladas + regressão logística (C escolhido na validação) | cerca de 1 min |
| `scripts/04_e3_finetune.py` | E3: ajuste fino completo, 5 frações × 2 inicializações × 5 sementes = 50 treinos | cerca de 3,5 h |
| `scripts/05_analysis.py` | Bootstrap, diferença com IC 95%, Wilcoxon, DeLong, Tabelas I e II e figuras dos resultados | segundos |
| `scripts/06_figuras_dados.py` | Figuras do método (desenho experimental, exemplos e pré-processamento) | segundos |

O E3 é longo; rode em `tmux`. Se for interrompido, rode de novo: treinos já gravados em `results/runs.csv` são pulados.

```bash
tmux new -s e3
mkdir -p results/logs
python -u scripts/04_e3_finetune.py | tee -a results/logs/e3.log
```

Teste rápido antes da rodada completa (grava em `results/fumaca/`, sem tocar nos resultados):

```bash
python scripts/04_e3_finetune.py --fumaca --sementes 0 --fracoes 0.05 1.0
```

Testes da divisão (vazamento entre conjuntos, estratificação e frações aninhadas):

```bash
python -m pytest -q tests
```

## Desenho experimental

- **Modelos:** DenseNet121 com a camada final trocada por uma saída. Humana: `densenet121-res224-chex` do [TorchXRayVision](https://github.com/mlmed/torchxrayvision) (1 canal, intensidades de −1024 a 1024). ImageNet: `IMAGENET1K_V1` do torchvision (3 canais, normalização do ImageNet).
- **Pré-processamento:** tons de cinza; imagem inteira redimensionada para 224 px no lado maior, com a proporção preservada e preenchimento preto até 224 × 224.
- **E3:** AdamW, taxa de aprendizado 1e-4, lote 16, precisão mista. Orçamento de até 2.070 passos (30 épocas com 100% do treino), igual em todas as frações, com validação a cada 69 passos e parada após 7 avaliações sem melhora na AUC de validação. Aumento de dados só no treino: rotação de até 10°, zoom de 0,9 a 1,1, brilho e contraste de até 10%, sem espelhamento.
- **Frações aninhadas** de 5, 10, 25, 50 e 100% do treino, com uma ordem sorteada por semente (`data/processed/ordem_treino.csv`). Para a mesma semente e fração, as duas inicializações usam as mesmas imagens, os mesmos lotes e o mesmo aumento de dados.
- **O conjunto de teste não escolhe nada:** parada antecipada, C da sonda linear e limiar de decisão (Youden) vêm da validação.
- Cada resultado registra o commit do código (`commit_git`).

## Estrutura

```text
configs/experimento.yaml   parâmetros do experimento
src/                       dados, modelos, treino, estatística e gráficos
scripts/                   etapas 00 a 06
tests/                     testes da divisão
docs/dados.md              dataset, limpeza e limitações
data/processed/            splits.csv e ordem_treino.csv (o cache e data/raw/ ficam fora do Git)
results/
  e1_e2.csv                E1 e E2
  runs.csv                 uma linha por treino do E3
  preds/                   notas de validação e teste de cada modelo
  curves/                  AUC de validação por avaliação de cada treino do E3
  analise/                 resumos, diferenças, DeLong, Tabelas I e II, número-resumo
  figures/                 figuras em PNG (300 dpi) e PDF
```

## Limitações

- Os rótulos vêm de limiares fixos de VHS (8,2 e 10), sem ajuste por raça nem confirmação por ecocardiograma.
- O modelo humano foi pré-treinado em radiografias frontais; as imagens dos cães são laterais.
- O dataset não traz identificador do animal, e não foi feita deduplicação: imagens repetidas entre treino e teste podem deixar a AUC levemente otimista (ver `docs/dados.md`).
- Base de um único conjunto público, com 5 sementes por configuração; com 5 pares, o Wilcoxon exato não chega a p < 0,05.

## Referências

- Li, J.; Zhang, Y. Regressive vision transformer for dog cardiomegaly assessment. *Scientific Reports*, 14, 1539, 2024. https://doi.org/10.1038/s41598-023-50063-x
- Irvin, J. et al. CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison. *AAAI*, 2019. https://doi.org/10.1609/aaai.v33i01.3301590
- Cohen, J. P. et al. TorchXRayVision: A library of chest X-ray datasets and models. *MIDL*, 2022. https://github.com/mlmed/torchxrayvision
- Sun, X.; Xu, W. Fast implementation of DeLong's algorithm for comparing the areas under correlated receiver operating characteristic curves. *IEEE Signal Processing Letters*, 21(11), 2014.

## License

The code in this repository is released under the [MIT License](LICENSE).

The DogHeart radiographs shown in the figures (Li and Zhang, 2024) are not covered by the MIT License; they remain under their original [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) license.
