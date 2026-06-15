# Trabalho Prático – Aprendizagem Automática Não-Supervisionada

## Estrutura do Projeto

```text
TP/
│
├── merges/
├── construcao/
├── resultados/
└── algoritmos-clustering/
```

---

## Informação Adicional

Este projeto inclui três documentos principais:

- **Relatório** → descrição metodológica e análise dos resultados obtidos;
- **Resultados.xlsx** → tabelas e métricas geradas pelos algoritmos;
- **documentacao_tecnica.md** → descrição detalhada da estrutura do projeto, scripts desenvolvidos e etapas de construção do dataset.

Para uma compreensão completa do projeto recomenda-se a consulta destes três documentos em conjunto.

---

## merges/

Contém os dados exportados pelo Fitbit e o script utilizado para consolidar múltiplos ficheiros CSV antes da construção do dataset.

---

## construcao/

Contém os scripts responsáveis pela:

- Construção do pré-dataset Fitbit;
- Integração dos dados do ActionDash;
- Integração dos dados meteorológicos;
- Integração dos dados contextuais;
- Recuperação de dados em falta;
- Limpeza e pré-processamento.

A subpasta `handling_process/` contém resultados intermédios gerados durante estas etapas.

---

## resultados/

Contém os datasets produzidos ao longo do projeto, incluindo:

- Dataset compacto;
- Dataset expandido;
- Dataset final utilizado para clustering.

Dataset final:

- 14029 observações
- 262 variáveis
- 0 valores em falta

---

## algoritmos-clustering/

Contém a implementação dos algoritmos de clustering.

```text
algoritmos-clustering/
│
├── DigitalBehaviour/
├── PhysicalActivity/
└── Context/
```

Cada pasta contém:

- Feature Selection;
- StandardScaler;
- PCA;
- K-Means;
- GMM;
- HDBSCAN;
- Agglomerative Clustering;
- Comparação automática dos resultados.

Os resultados produzidos por cada algoritmo são guardados em:

```text
outputs/results/
```

---

## Pipeline

```text
Fitbit
 + ActionDash
 + Weather
 + Context
        ↓
Construção do Dataset
        ↓
Recuperação e Limpeza
        ↓
Dataset Final
        ↓
Feature Selection
        ↓
StandardScaler
        ↓
PCA
        ↓
Clustering
(K-Means, GMM, HDBSCAN e Agglomerative)
        ↓
Comparação Final
```
