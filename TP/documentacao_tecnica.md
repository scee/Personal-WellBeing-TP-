# Trabalho Prático – Aprendizagem Automática Não-Supervisionada

## Objetivo

Este projeto teve como objetivo construir um dataset multimodal a partir de diferentes fontes de dados pessoais e aplicar técnicas de Aprendizagem Automática Não-Supervisionada para identificar padrões de comportamento.

Os dados utilizados foram obtidos a partir de:

- Fitbit Charge 4 (dados biométricos e fisiológicos);
- ActionDash (utilização do smartphone);
- Dados meteorológicos;
- Dados contextuais (estado emocional e episódios de stress).

---

# Estrutura do Projeto

```text
TP/
│
├── merges/
├── construcao/
├── resultados/
└── algoritmos-clustering/
```

---

# 1. Pasta `merges`

Contém os scripts utilizados para consolidar os dados exportados pelo Fitbit.

## Estrutura

```text
merges/
│
├── merges.py
└── data/
```

## Função

O script `merges.py` foi utilizado para unir múltiplos ficheiros CSV exportados pelo Fitbit em conjuntos de dados consolidados.

A pasta `data/` contém os dados originais exportados pelo Fitbit, organizados por categoria.

Exemplos:

- Frequência cardíaca;
- Sono;
- Variabilidade da frequência cardíaca;
- Temperatura corporal;
- Passos;
- Distância;
- Calorias;
- Ficheiros JSON exportados pelo Fitbit.

**Nota:** Estes ficheiros representam apenas os dados brutos utilizados como ponto de partida para a construção do dataset.

---

# 2. Pasta `construcao`

Contém todos os scripts responsáveis pela construção e preparação do dataset final.

## Estrutura

```text
construcao/
│
├── build_fitbit_dataset_final.py
├── fix_actiondash_in_expanded_dataset.py
├── fix_weather_in_expanded_dataset.py
├── patch_fitbit_activity_into_dataset.py
├── prepare_dataset_ml_final.py
├── prepare_dataset_ml_final_with_context.py
├── clean_dataset_for_unsupervised.py
│
├── data/
│
└── handling_process/
```

---

## Principais Scripts

### build_fitbit_dataset_final.py

Responsável pela construção do pré-dataset Fitbit.

Integra:

- Sono;
- Frequência cardíaca;
- HRV;
- Temperatura corporal;
- Passos;
- Distância;
- Calorias;
- Saturação de oxigénio.

---

### fix_actiondash_in_expanded_dataset.py

Integra os dados do ActionDash no dataset expandido.

Permite associar:

- Tempo de utilização do smartphone;
- Número de desbloqueios;
- Número de notificações.

---

### fix_weather_in_expanded_dataset.py

Integra os dados meteorológicos.

Permite associar:

- Temperatura;
- Humidade;
- Nebulosidade;
- Chuva;
- Vento;
- Índice UV.

---

### patch_fitbit_activity_into_dataset.py

Recupera e reintegra variáveis Fitbit que não estavam a ser corretamente associadas ao dataset.

Utilizado para melhorar a cobertura de:

- Passos;
- Distância;
- Calorias;
- Temperatura corporal.

---

### prepare_dataset_ml_final.py

Gera a primeira versão do dataset preparado para Machine Learning.

---

### prepare_dataset_ml_final_with_context.py

Adiciona informação contextual:

- Estado emocional;
- Episódios de stress;
- Variáveis de contexto.

---

### clean_dataset_for_unsupervised.py

Executa o pré-processamento final:

- Remoção de colunas redundantes;
- Remoção de colunas duplicadas;
- Remoção de atributos sem variabilidade;
- Tratamento de valores em falta;
- Imputação de dados.

---

## Pasta `handling_process`

Contém os resultados intermédios gerados ao longo do desenvolvimento.

Exemplos:

- Correções do ActionDash;
- Correções dos dados meteorológicos;
- Recuperação de dados Fitbit;
- Relatórios de missing values;
- Relatórios de limpeza;
- Versões intermédias dos datasets.

Esta pasta existe apenas para documentar e reproduzir todas as etapas realizadas durante a construção do dataset.

---

# 3. Pasta `resultados`

Contém os datasets finais utilizados no trabalho.

## Estrutura

```text
resultados/
│
├── dataset_compacto.xlsx
├── dataset_AA2_expandido(final).xlsx
├── dataset_ml_final_context.xlsx
├── dataset_ml_final_context.csv
├── actiondash_dataset.xlsx
└── weather_dataset.xlsx
```

---

## Descrição dos Ficheiros

### dataset_compacto.xlsx

Dataset construído seguindo a estrutura base utilizada pelo professor.

---

### dataset_AA2_expandido(final).xlsx

Versão expandida do dataset.

Inclui:

- Variáveis horárias;
- Dados Fitbit;
- Dados meteorológicos;
- Dados ActionDash;
- Dados contextuais.

---

### dataset_ml_final_context.xlsx

Dataset final utilizado pelos algoritmos de clustering.

Características:

- 14029 observações;
- 262 variáveis;
- Sem valores em falta.

---

### dataset_ml_final_context.csv

Versão CSV do dataset final.

---

### actiondash_dataset.xlsx

Dados recolhidos através da aplicação ActionDash.

---

### weather_dataset.xlsx

Dados meteorológicos utilizados no projeto.

---

# 4. Pasta `algoritmos-clustering`

Contém toda a implementação dos algoritmos de Aprendizagem Automática Não-Supervisionada.

## Estrutura

```text
algoritmos-clustering/
│
├── data/
│
├── DigitalBehaviour/
├── PhysicalActivity/
└── Context/
```

---

# Organização dos Grupos de Variáveis

Optou-se por não aplicar os algoritmos diretamente ao conjunto completo de variáveis.

Em vez disso, as variáveis foram divididas em três grupos distintos para facilitar a interpretação dos resultados.

---

## DigitalBehaviour

Representa o comportamento digital do utilizador.

Inclui:

- Tempo de utilização do smartphone;
- Número de desbloqueios;
- Número de notificações;
- Métricas horárias de utilização.

---

## PhysicalActivity

Representa o estado fisiológico e atividade física.

Inclui:

- Frequência cardíaca;
- Sono;
- HRV;
- Temperatura corporal;
- Passos;
- Distância;
- Calorias.

---

## Context

Representa fatores externos e emocionais.

Inclui:

- Estado emocional;
- Episódios de stress;
- Hora do dia;
- Dia da semana;
- Dados meteorológicos.

---

# Estrutura Interna de Cada Grupo

```text
DigitalBehaviour/
│
├── feature_handler.py
├── k-means.py
├── gmm.py
├── _hdbscan.py
├── agglomerative_scan.py
├── compare.py
│
└── outputs/
    └── results/
```

A mesma estrutura é utilizada em:

- DigitalBehaviour
- PhysicalActivity
- Context

---

# Descrição dos Scripts

## feature_handler.py

Responsável por:

- Seleção das features;
- Normalização através de StandardScaler;
- Redução de dimensionalidade com PCA;
- Preparação dos dados para clustering.

---

## k-means.py

Executa o algoritmo K-Means.

Produz:

- Métricas;
- Clusters;
- Gráficos;
- Resumos estatísticos.

---

## gmm.py

Executa o Gaussian Mixture Model (GMM).

Produz:

- Métricas;
- Clusters;
- Gráficos;
- Resumos estatísticos.

---

## _hdbscan.py

Executa o algoritmo HDBSCAN.

Produz:

- Métricas;
- Clusters;
- Gráficos;
- Resumos estatísticos.

---

## agglomerative_scan.py

Executa o Agglomerative Clustering.

Produz:

- Métricas;
- Clusters;
- Gráficos;
- Resumos estatísticos.

---

## compare.py

Compara automaticamente os resultados dos algoritmos executados.

Produz:

- Tabelas comparativas;
- Gráficos comparativos;
- Resumo final dos algoritmos.

---

# Resultados Gerados

Todos os resultados são guardados automaticamente em:

```text
outputs/results/
```

Incluindo:

- Métricas dos algoritmos;
- Clusters gerados;
- Resumos estatísticos;
- Gráficos;
- Comparações finais.

---

# Pipeline Completa

```text
Dados Fitbit
        +
Dados ActionDash
        +
Dados Meteorológicos
        +
Dados Contextuais
            ↓
Construção do Pré-Dataset
            ↓
Integração das Fontes
            ↓
Recuperação de Dados
            ↓
Limpeza e Pré-Processamento
            ↓
Dataset Final
(14029 linhas × 262 variáveis)
            ↓
Feature Selection
            ↓
StandardScaler
            ↓
PCA
            ↓
K-Means
GMM
HDBSCAN
Agglomerative Clustering
            ↓
Comparação Final dos Algoritmos
```

---

# Resultado Final

Dataset utilizado para clustering:

- 14029 observações
- 262 variáveis
- 0 valores em falta

Algoritmos aplicados:

- K-Means
- Gaussian Mixture Models (GMM)
- HDBSCAN
- Agglomerative Clustering

Os resultados detalhados encontram-se nos ficheiros Excel e nos gráficos gerados automaticamente pelos scripts.