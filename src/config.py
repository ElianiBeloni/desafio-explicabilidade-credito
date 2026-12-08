"""Parâmetros da análise, declarados antes de olhar o teste (conferidos só na validação)."""

SEMENTE = 20261117          # a mesma do gerador e do treino do modelo
THREADS = 2                 # como no treino do CatBoost

# Seleção dos casos: linha com previsão mais próxima destes quantis das previsões
QUANTIS_CASOS = {"baixo": 0.10, "intermediario": 0.50, "alto": 0.90}

# Fidelidade (teste de remoção)
K_REMOCAO = 3               # quantas features removemos
N_REFERENCIA = 200          # linhas do treino usadas como referência
N_ALEATORIOS = 20           # trios aleatórios por linha, para comparação
N_AMOSTRA = 300             # linhas sorteadas do split (mais os 3 casos)

# Estabilidade (perturbação)
EPS_PERTURBACAO = 0.02      # ruído multiplicativo de até ±2% nas contínuas
N_PERTURBACOES = 30         # perturbações por linha
TOP_ESTAB = 3               # tamanho do top comparado

# Tempo
REPETICOES_TEMPO = 3

# Domínios do DICIONARIO_DADOS.md para as variáveis contínuas (None = sem limite explícito).
# Inteiros (contagens, prazos, meses) e categorias NÃO são perturbados.
DOMINIOS = {
    "receita_mensal": (2_000, 300_000),
    "variacao_receita_3m": (-0.65, 0.65),
    "volatilidade_receita_6m": (0.025, 0.65),
    "margem_liquida": (-0.15, 0.50),
    "saldo_medio": (0.01, None),
    "despesas_fixas_mensais": (0.0, None),
    "divida_atual": (0.0, None),
    "comprometimento_receita": (0.001, 0.90),
    "percentual_vendas_cartao": (0.03, 0.99),
    "taxa_chargeback_90d": (0.0, 0.20),
    "valor_solicitado": (0.0, None),
    "ticket_medio": (10, 2_500),
}


def como_dict() -> dict:
    return {k: v for k, v in globals().items() if k.isupper()}
