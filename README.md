# Desafio 01 — Explicabilidade de Risco de Crédito

Este repositório explica as previsões de um classificador CatBoost de inadimplência em 90 dias, treinado com dados sintéticos, usando **SHAP exato para árvores (TreeSHAP), em log-odds**. Também avalia se essas explicações são fiéis ao modelo, estáveis e baratas de calcular. É a solução do Desafio 1 (AI Research) do processo seletivo de estágio em HPC, MLOps e AI Research da CloudWalk × IMPA Tech.

**Resultados no teste:**

- **Fidelidade:** remover as 3 features mais importantes segundo o SHAP muda a previsão mais do que remover 3 features ao acaso em **85% das linhas** (IC 95%: 81% a 89%).
- **Estabilidade:** com ruído de ±2% nas entradas, a ordem das features quase não muda (Spearman mediano de **0,995**).
- **Custo:** cerca de **8 ms** por caso.
- **Correlação:** receita e despesas fixas têm VIF de cerca de 13 e 6,4. Por isso, as contribuições dessas features devem ser lidas em grupo.

## Entregáveis

| Arquivo | Conteúdo |
| :--- | :--- |
| [`1_explicabilidade_credito.ipynb`](1_explicabilidade_credito.ipynb) | Análise completa, executada e com saídas salvas: método, três casos, fidelidade, estabilidade, tempo, correlação, limitações e melhorias |
| [`relatorio/relatorio.pdf`](relatorio/relatorio.pdf) | Relatório de até 2 páginas, gerado em Quarto a partir de [`relatorio/relatorio.qmd`](relatorio/relatorio.qmd) |
| [`experimentos/`](experimentos/) | Resultados de cada experimento (JSON, CSV, figuras e log), para o teste e para a validação |

## Experimentos

| ID | O que foi testado | Resultado (teste) |
| :--: | :--- | :--- |
| 00 | Aditividade e repetição do TreeSHAP | Erro de 6e-15; idêntico ao repetir (prova implementação e determinismo, não fidelidade) |
| 01 | Três casos pelos quantis 10/50/90% da previsão | S0007173 (6,4%), S0016371 (18,0%), S0005455 (53,5%) |
| 02 | Fidelidade: remover o top-3 vs 3 aleatórias, com referência de 200 linhas do treino | 85% das linhas; correlação de 0,993 entre Σφ e a mudança observada |
| 03 | Estabilidade: ±2% nas 12 contínuas, respeitando o dicionário | Spearman mediano de 0,995; top-1 estável em 287 de 303 linhas |
| 04 | Tempo: modo exato vs aproximado | ~8 ms vs ~3 ms por caso; o aproximado troca o top-1 em 16% das linhas, então o exato foi mantido |
| 05 | Correlação e incerteza: VIF (treino) e IC 95% de Wilson; nenhum modelo novo é treinado | VIF da receita ≈ 13 e das despesas ≈ 6,4; ICs de Wilson da fidelidade e da estabilidade |

Os parâmetros foram fixados e conferidos na validação, e o teste foi usado uma vez. A semente é `20261117`, a mesma do gerador e do treino do modelo.

## Como executar

Requer [uv](https://docs.astral.sh/uv/). Se o comando `uv` não estiver no PATH, use `python -m uv`. Rode tudo a partir da raiz do repositório.

O ambiente base do desafio (`pyproject.toml` e `uv.lock` na raiz) ficou **intacto**, como pede o enunciado, e os hashes conferem com o `MANIFESTO.json`. A solução usa um **ambiente próprio**, em [`solucao/pyproject.toml`](solucao/pyproject.toml) e `solucao/uv.lock`. Ele repete as mesmas versões do ambiente base e acrescenta, fixadas, as ferramentas da solução:

| Pacote | Versão | Uso |
| :--- | :---: | :--- |
| `statsmodels` | 0.15.0 | VIF e IC de Wilson |
| `nbconvert`, `nbformat`, `ipykernel` | 7.17.2, 5.11.1, 7.4.0 | executar o notebook |
| `pyyaml` | 6.0.4 | o Quarto executar Python no relatório |
| `pytest` | 8.4.2 | testes rápidos da solução |

O SHAP vem do próprio CatBoost 1.2.8, do ambiente base, sem bibliotecas extras de explicabilidade.

```bash
uv sync --frozen --project solucao
uv run --frozen --project solucao python scripts/rodar_tudo.py --split validacao   # confere o protocolo
uv run --frozen --project solucao python scripts/rodar_tudo.py --split teste       # análise final (~2 min em CPU)
uv run --frozen --project solucao jupyter nbconvert --to notebook --execute --inplace 1_explicabilidade_credito.ipynb
uv run --frozen --project solucao python -m pytest tests -v                        # testes rápidos da solução
```

O PDF do relatório é gerado **remotamente** pelo GitHub Actions ([`.github/workflows/relatorio.yml`](.github/workflows/relatorio.yml)) a cada alteração. Ele roda os testes, renderiza `relatorio/relatorio.qmd` com Quarto e Typst, lendo os resultados de `experimentos/`, e publica o PDF como artefato do build. A versão do PDF no repositório é a gerada por esse build. Para gerar localmente, instale o [Quarto](https://quarto.org) e rode `quarto render relatorio/relatorio.qmd`, com `QUARTO_PYTHON` apontando para o Python de `solucao/.venv`.

## Estrutura

```
1_explicabilidade_credito.ipynb   análise completa; só orquestra, importando de src/
src/
  config.py                parâmetros declarados antes do teste
  caminhos.py              pasta de resultados de cada experimento
  explicador.py            modelo, escore em log-odds e SHAP (TreeSHAP do CatBoost)
  casos.py                 seleção dos três casos e explicação em texto
  fidelidade.py            teste de remoção (top-k vs k aleatórias)
  estabilidade.py          perturbações válidas e medidas de comparação
  tempos.py                preparação vs explicação por caso; exato vs aproximado
  estatistica.py           VIF e IC de Wilson (apoio à crítica; não treina modelo)
  graficos.py              figuras
  pipeline.py              encadeia os experimentos 00 a 05
scripts/rodar_tudo.py      roda a análise completa sem o notebook
solucao/                   ambiente próprio da solução (pyproject.toml + uv.lock)
experimentos/NN_nome/      saídas de cada experimento, separadas em teste/ e validacao/
relatorio/                 relatório em Quarto (.qmd) e o PDF gerado pelo GitHub Actions
.github/workflows/         roda os testes e gera o PDF a cada push
tests/                     testes rápidos (aditividade, determinismo, seleção, perturbação)
01-explicabilidade/        materiais fornecidos (dados, modelo, predizer.py), sem alterações
pyproject.toml, uv.lock    ambiente base do desafio, sem alterações
```

## Limitações

- **Dados sintéticos:** a explicação descreve este modelo, não o risco real nem a fórmula geradora.
- **Features correlacionadas** (VIF alto): o SHAP pode dividir ou deslocar o crédito entre elas.
- **A referência muda os números:** folhas do treino no TreeSHAP; 200 linhas no teste de remoção.
- **O teste de remoção supõe features independentes** e pode criar combinações irreais.
- **Fidelidade alta não prova utilidade** para um analista.
- **Estabilidade:** não foi testada em features inteiras ou categóricas.
- **Tempo:** medido em uma única máquina.
- **Sem interpretação causal.**

## Melhorias futuras

1. **SHAP intervencional com as features monetárias agrupadas** em um único fator, avaliado com perturbações que preservem as relações entre receita, dívida e saldo. É a primeira que eu investigaria.
2. **Variar o tamanho da referência** (50, 200, 1.000 linhas).
3. **Comparar com LIME ou KernelSHAP** nas mesmas medidas.
4. **Usar uma regressão logística (GLM) como modelo interpretável de referência**, comparando as contribuições $\hat\beta_j(x_j-\bar x_j)$ com as do CatBoost.
5. **Testar a utilidade das explicações com usuários.**

## Testes dos materiais fornecidos

```bash
uv run --frozen python -m unittest discover -s 01-explicabilidade -p 'test_*.py' -v
```

No Windows, `test_generated_artifacts_are_reproducible` falha só em `features.json`. O motivo é que `gerar_dados.py` grava o arquivo com `write_text`, que no Windows converte `\n` em `\r\n` e muda o hash. Os CSVs regenerados batem byte a byte e os outros 5 testes passam. O `.gitattributes` preserva os bytes dos arquivos versionados, e `MANIFESTO.json` contém o SHA-256 de cada arquivo de apoio original.

## Referências

LUNDBERG, S. M.; LEE, S.-I. A Unified Approach to Interpreting Model Predictions. *NeurIPS*, 2017. Disponível em: https://arxiv.org/abs/1705.07874.

LUNDBERG, S. M. et al. From local explanations to global understanding with explainable AI for trees. *Nature Machine Intelligence*, v. 2, p. 56–67, 2020. DOI: 10.1038/s42256-019-0138-9.

PROKHORENKOVA, L. et al. CatBoost: unbiased boosting with categorical features. *NeurIPS*, 2018. Disponível em: https://arxiv.org/abs/1706.09516.

MOLNAR, C. *Interpretable Machine Learning*. 2. ed., 2022. Disponível em: https://christophm.github.io/interpretable-ml-book/.

WILSON, E. B. Probable inference, the law of succession, and statistical inference. *Journal of the American Statistical Association*, v. 22, n. 158, p. 209–212, 1927.

## Declaração de uso de IA

Este trabalho foi desenvolvido com o apoio do **Claude Code** (Anthropic), assistente de programação com IA, sob a orientação da autora. A IA ajudou na escrita e organização do código, na execução dos experimentos e na redação dos textos. As decisões de método foram tomadas pela autora: o SHAP em log-odds, ligado à sua formação em modelos lineares generalizados, os testes de fidelidade por remoção e de estabilidade por perturbação, e o uso de VIF e IC de Wilson como apoio estatístico à crítica.

**Autoria:** Eliani Magalhães Beloni
