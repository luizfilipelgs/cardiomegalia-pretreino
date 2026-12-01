# Dados: DogHeart

## Origem

- Dataset: DogHeart (Li e Zhang, 2024), Zenodo, DOI [10.5281/zenodo.24162813](https://zenodo.org/records/24162813), licença CC BY 4.0.
- Arquivo usado: `Dog_Heart.zip` (classificação), md5 `98e4592456f3d093e788e9fd083a0882`, idêntico ao publicado no Zenodo.
- O `Dog_Heart_Points.zip` (pontos para o VHS) não é usado.
- Local: `data/raw/Dog_Heart/` (fora do Git).

## Estrutura do arquivo

```text
Dog_Heart/
├── Train/{Large,Normal,Small}/
├── Valid/{Large,Normal,Small}/
└── Test/Images/            sem rótulo, não usado neste estudo
```

| Pasta | Large | Normal | Small | Total |
| --- | --- | --- | --- | --- |
| Train | 619 | 573 | 208 | 1.400 |
| Valid | 76 | 91 | 33 | 200 |
| **Rotuladas** | **695** | **664** | **241** | **1.600** |
| Test (sem rótulo) | | | | 400 |

As contagens batem com a Tabela 1 do artigo original. O rótulo vem da pasta. Classes definidas pelo VHS (Vertebral Heart Score): small < 8,2; normal de 8,2 a 10; large > 10.

Formato: 1.595 PNG (RGBA, sem transparência efetiva) e 5 JPG, todos em `Train/`. Tamanhos variados (PNG de 345 a 1.051 px de largura). No pré-processamento, cada imagem é convertida para tons de cinza e redimensionada inteira para 224 px no lado maior, com a proporção preservada e preenchimento preto até 224 × 224 (`src/data.py`, função `preprocess`). Não se usa recorte central, porque as imagens são mais largas que altas (proporção mediana largura/altura de 1,25) e o recorte central descartaria as faixas laterais da imagem.

Na extração, foram ignorados os arquivos de sistema do macOS (`__MACOSX/` e `.DS_Store`).

## Limpeza: exclusão das imagens de id 1 a 80

**Critério.** Foram excluídas as imagens rotuladas cujo nome segue o padrão `<id>_<valor>_<flag>.<ext>` (expressão regular em `configs/experimento.yaml`, chave `dados.excluir_nome_regex`). As demais imagens têm nome só numérico (`<id>.png`). O critério é aplicado pelo nome do arquivo, então qualquer pessoa pode reproduzi-lo sem inspeção visual.

**Quantidade.** São 80 imagens, todas em `Train/`, com ids de 1 a 80. Não há nenhuma em `Valid/`. Em `Test/Images/` há outras 12 com o mesmo padrão (ids 81 a 92), mas essa pasta não é usada.

**Justificativa.**

1. **Medidas desenhadas sobre a imagem.** A maior parte dessas imagens traz as linhas de medição do VHS (eixos do coração, segmentos de vértebras) e, em várias, o valor escrito, por exemplo "VHS = 5.7 v + 6.6 v = 12.3 v" em `1_12.3_1.png` e "VHS 12.8v" em `61_12.8_1.png`. Como esse valor define a classe, o modelo poderia aprender a ler a anotação em vez de avaliar a silhueta cardíaca. Algumas das 80 não mostram marcação visível (por exemplo, ids 30 a 37), mas foram excluídas pelo mesmo critério de nome, para manter a regra objetiva.
2. **Valor numérico no nome do arquivo.** Nos casos conferidos em que a imagem traz o VHS escrito, o segundo campo do nome coincide com esse valor, por exemplo `53_10.2_0.png` mostra "VHS: 10.2". Por isso, neste documento o segundo campo é tratado como o VHS da imagem. Os autores do dataset não documentam o significado dos campos do nome; o terceiro campo (0 ou 1) não foi interpretado.
3. **Inconsistência entre o valor do nome e a classe.** Lendo o segundo campo como VHS (item 2), em 16 das 80 imagens esse valor não corresponde à classe da pasta pelos limiares do artigo original (8,2 e 10):

   | Arquivo | VHS no nome | Classe esperada |
   | --- | --- | --- |
   | `Large/30_9.9_0.png` | 9,9 | Normal |
   | `Large/34_9.9_0.png` | 9,9 | Normal |
   | `Normal/11_10.8_1.png` | 10,8 | Large |
   | `Normal/19_11.4_1.png` | 11,4 | Large |
   | `Normal/32_10.8_0.png` | 10,8 | Large |
   | `Normal/37_11.7_1.png` | 11,7 | Large |
   | `Normal/45_8.0_0.png` | 8,0 | Small |
   | `Normal/53_10.2_0.png` | 10,2 | Large |
   | `Normal/56_10.2_0.png` | 10,2 | Large |
   | `Normal/78_10.2_0.png` | 10,2 | Large |
   | `Small/14_9.4_0.png` | 9,4 | Normal |
   | `Small/21_9.8_0.png` | 9,8 | Normal |
   | `Small/40_9.4_0.png` | 9,4 | Normal |
   | `Small/50_8.6_0.png` | 8,6 | Normal |
   | `Small/51_9.7_0.png` | 9,7 | Normal |
   | `Small/66_8.8_0.png` | 8,8 | Normal |

4. **Características diferentes do restante do dataset.** Os 5 JPG do dataset estão todos nesse grupo, os tamanhos variam de 345×345 a 2.840×2.416 px, e várias imagens têm letras de painel ("A", "(C)", "2B") e textos em português ("Eixo Menor", "Eixo Maior"). A origem dessas imagens não é informada pelos autores.
5. **Repetição dentro do grupo.** `1_12.3_1.png` (589×503) e `65_12.3_1.jpg` (2.840×2.416) mostram, na inspeção visual, a mesma figura em resoluções diferentes.

**Imagens excluídas (80).**

- Large (39): 1, 2, 3, 4, 5, 8, 9, 10, 16, 18, 22, 30, 31, 33, 34, 36, 41, 42, 43, 49, 52, 54, 55, 57, 58, 59, 60, 61, 62, 63, 64, 65, 69, 71, 72, 73, 76, 77, 80
- Normal (35): 6, 7, 11, 12, 13, 15, 17, 19, 20, 23, 24, 25, 26, 27, 28, 29, 32, 35, 37, 38, 39, 44, 45, 46, 47, 48, 53, 56, 67, 68, 70, 74, 75, 78, 79
- Small (6): 14, 21, 40, 50, 51, 66

Os números são o id, que é o primeiro campo do nome. Exemplo: o id 1 corresponde a `Train/Large/1_12.3_1.png`.

**Base final.**

| | Large | Normal | Small | Total |
| --- | --- | --- | --- | --- |
| Train (original) | 580 | 538 | 202 | 1.320 |
| Valid (original) | 76 | 91 | 33 | 200 |
| **Rotuladas após limpeza** | **656** | **629** | **235** | **1.520** |

Tarefa binária: 656 positivas (large, 43,2%) e 864 negativas (normal + small).

Divisão prevista (estratificada, semente fixa): 304 teste (20%), 122 validação (10% do restante) e 1.094 treino. Frações de treino: 55, 109, 274, 547 e 1.094 imagens. O script de divisão calcula esses números a partir das porcentagens, sem valores fixos no código.

## O que não foi analisado e limitações

**Duplicidade de imagens não foi tratada.** Fora a exclusão acima, não foi feita deduplicação. Não se verificou de forma sistemática:

- se a mesma radiografia aparece mais de uma vez (cópias com recorte ou tamanho diferentes);
- se o mesmo cão aparece em mais de uma imagem;
- se imagens repetidas aparecem em classes diferentes.

**Por que não foi feito.** O dataset não traz identificador do animal nem do exame. Uma comparação automática por semelhança de imagem, testada durante a preparação, não separou com confiança as cópias reais de radiografias de cães diferentes. Sem um critério confiável e reproduzível, optou-se por não excluir nem agrupar imagens por suspeita de duplicidade.

**Observação não sistemática.** Durante a inspeção visual, foram vistos alguns pares de imagens que parecem idênticas e estão em classes diferentes, por exemplo `Train/Large/392.png` e `Train/Normal/480.png`. Esses casos não foram removidos, e não se sabe quantos outros existem.

**Possíveis efeitos (não medidos).**

- Se houver imagens repetidas entre treino e teste, a AUC no teste pode ficar otimista.
- Se houver cópias com rótulos diferentes, isso é ruído de rótulo.
- As duas inicializações (humana e ImageNet) usam exatamente as mesmas divisões, então ficam expostas às mesmas imagens repetidas. Não foi verificado se o efeito sobre as duas é igual.

Essas limitações devem constar em Ameaças à validade no artigo.

**Outras limitações do dataset** (já previstas no plano):

- As classes são definidas por limiares fixos de VHS (iguais para todos os cães). O dataset não traz raça nem diagnóstico por ecocardiograma.
- As imagens do DogHeart são laterais. O CheXpert, usado no pré-treino do modelo A, é formado em sua maioria por radiografias frontais.
