# 🛒 Sistema Local de Recomendação de Produtos com NLP e Grafo — de reviews a recomendações com DistilBERT, grafo de similaridade e MLP

### Python · PyTorch · Transformers (DistilBERT) · NetworkX · scikit-learn · NumPy · pandas · Matplotlib · Jupyter · NLP · Recommendation Systems · Graph Analysis · Batch Processing

![python](https://img.shields.io/badge/python-PyTorch-4a5563) ![modelo](https://img.shields.io/badge/modelo-DistilBERT%20%2B%20MLP-2a78d6) ![licen%C3%A7a](https://img.shields.io/badge/licen%C3%A7a-n%C3%A3o%20definida-4a5563)

## Status

🟢 **Concluído — Projeto de portfólio / Machine Learning e NLP**

Sistema de recomendação de produtos desenvolvido com uma arquitetura **totalmente offline**, combinando **NLP, análise de grafos, Machine Learning e processamento em batches**.

O sistema recebe reviews de usuários, gera embeddings semânticos com **DistilBERT**, constrói um grafo de produtos com base na similaridade semântica entre reviews e utiliza um **MLP em PyTorch** para prever a nota média dos produtos.

A solução também possui um mecanismo de recomendação que compara uma nova review com os embeddings dos produtos e retorna os itens mais semanticamente relevantes.

---

## Descrição / Contexto

A proposta é construir um pipeline completo de recomendação sem depender de datasets externos ou serviços online.

```mermaid
flowchart TB
    subgraph nlp["NLP"]
        a1["Reviews"] --> a2["DistilBERT"] --> a3["Embeddings semânticos"]
    end
    subgraph grafo["Grafo e features"]
        b1["Grafo de produtos"] --> b2["Features médias"]
    end
    subgraph rec["Modelo e recomendação"]
        c1["MLP"] --> c2["Predição de ratings"] --> c3["Similarity search"] --> c4["Top 3 recomendações"]
    end
    a3 --> b1
    b2 --> c1
```

O projeto foi estruturado para demonstrar competências práticas em:

- Machine Learning;
- NLP;
- Recommendation Systems;
- Graph Analysis;
- Batch Processing;
- Data Engineering.

---

## 🎯 Objetivo

Desenvolver um sistema local de recomendação capaz de:

- Processar reviews;
- Extrair representações semânticas;
- Identificar relações entre produtos;
- Construir um grafo de similaridade;
- Gerar features agregadas;
- Prever ratings;
- Recomendar produtos para novas reviews;
- Executar o pipeline sem depender de datasets externos.

---

## 🏗️ Arquitetura

```mermaid
flowchart TB
    rv["Product Reviews"] --> db["DistilBERT<br/>NLP Embeddings"]
    db --> me["Mean Product Embeddings"]
    db --> sg["Similarity Graph"]
    me --> mlp["MLP<br/>PyTorch"]
    mlp --> pr["Predicted Rating"] --> rc["Recommendation"] --> t3["Top 3 Products"]
```

---

## 🧩 Características do Pipeline

#### Offline

O pipeline foi desenvolvido para funcionar localmente, sem depender de datasets externos durante o experimento.

#### Batch-ready

As etapas de embeddings e treinamento utilizam processamento em batches para organização e eficiência computacional.

#### Modular

As etapas de NLP, graph analysis, modelagem e recomendação são separadas conceitualmente, permitindo evolução independente dos componentes.

#### Extensível

O pipeline pode ser adaptado para:

- Datasets reais;
- Novos produtos;
- Mais reviews;
- Outros modelos NLP;
- Sistemas de recomendação mais avançados;
- Execução em cloud.

---

## ⚙️ Funcionamento — Pipeline

---

## 1. Criação do Dataset

O projeto utiliza um dataset local sintético contendo:

- 10 produtos;
- 5 reviews por produto;
- Ratings simulados;
- Estrutura adequada para experimentação do pipeline.

```mermaid
flowchart LR
    A["10 produtos"] --> B["5 reviews por produto"] --> C["Dataset local"]
```

A utilização de dados locais permite executar todo o experimento sem depender de downloads externos de datasets.

---

## 2. Embeddings com DistilBERT

Cada review é processada utilizando **DistilBERT**.

O pipeline utiliza:

- `AutoTokenizer`;
- `AutoModel`.

As reviews são convertidas em embeddings contextualizados.

```mermaid
flowchart LR
    r["Review"] --> t["AutoTokenizer"] --> d["DistilBERT"] --> e["Embedding"]
```

Os embeddings utilizados possuem **768 dimensões**.

---

## 3. Batch Processing

O processamento dos embeddings é realizado em batches para reduzir o consumo de memória e organizar o processamento de grandes volumes de texto.

```mermaid
flowchart LR
    r["Reviews"] --> b1["Batch 1"]
    r --> b2["Batch 2"]
    r --> b3["Batch 3"]
    r --> bn["..."]
    b1 --> e["Embeddings"]
    b2 --> e
    b3 --> e
    bn --> e
```

O mesmo conceito é utilizado no treinamento do MLP por meio do `DataLoader` do PyTorch.

---

## 4. Grafo de Produtos

Após gerar os embeddings, o sistema constrói um grafo utilizando **NetworkX**.

#### Estrutura

```text
Produto = Nó
Produto similar = Aresta
```

Produtos cujas reviews apresentam similaridade semântica acima do threshold definido recebem uma conexão.

```mermaid
flowchart LR
    pa["Product A"] --- pb["Product B"]
    pa --- pc["Product C"]
    pb --- pc
```

A similaridade é calculada com **cosine similarity**.

---

## 5. Visualização do Grafo

O grafo é visualizado utilizando:

- NetworkX;
- Matplotlib.

A visualização permite observar:

- Produtos conectados;
- Relações semânticas;
- Estrutura de similaridade;
- Agrupamentos de produtos.

---

## 6. Features Médias por Produto

Para cada produto são calculadas duas informações principais:

#### Embedding médio

As representações das reviews de um mesmo produto são agregadas para formar um embedding médio.

```mermaid
flowchart LR
    r1["Review 1"] --> me["Mean Embedding"]
    r2["Review 2"] --> me
    r3["Review 3"] --> me
    r4["Review 4"] --> me
    r5["Review 5"] --> me
```

#### Rating médio

As notas das reviews também são agregadas:

```mermaid
flowchart LR
    A["Ratings"] --> B["Average Rating"]
```

Essas informações formam a base para o treinamento do modelo preditivo.

---

## 7. MLP para Predição de Ratings

O projeto utiliza um **Multi-Layer Perceptron (MLP)** em PyTorch para mapear os embeddings médios dos produtos para suas respectivas notas médias.

```mermaid
flowchart LR
    A["Mean Product Embedding"] --> B["MLP"] --> C["Predicted Rating"]
```

#### Treinamento

O modelo utiliza:

- PyTorch;
- `DataLoader`;
- Batch Processing;
- Otimizador Adam;
- Loss MSE.

---

## 8. Função de Recomendação

O sistema recebe uma nova review de usuário e executa:

```mermaid
flowchart LR
    n["Nova review"] --> d["DistilBERT"] --> e["Embedding"] --> cs["Cosine similarity"]
    pe["Embeddings dos produtos"] --> cs
    cs --> rk["Ranking"] --> t3["Top 3 produtos"]
```

A recomendação é baseada na proximidade semântica entre a review do usuário e os embeddings médios dos produtos.

---

## 🔎 Exemplo de Funcionamento

Usuário: *"Produto confortável, boa qualidade e ótimo desempenho."*

```mermaid
flowchart LR
    e["Embedding da review"] --> c["Comparação com produtos"] --> r["Ranking por similaridade"] --> t["Top 3 produtos recomendados"]
```

---

## 🛠️ Tecnologias

| Categoria | Tecnologia |
|---|---|
| Linguagem | Python |
| Deep Learning | PyTorch |
| NLP | Hugging Face Transformers |
| Modelo NLP | DistilBERT |
| Embeddings | DistilBERT |
| Similaridade | cosine similarity |
| Graph Analysis | NetworkX |
| Machine Learning | MLP |
| Codificação | scikit-learn / LabelEncoder |
| Visualização | Matplotlib |
| Dados | NumPy · pandas |
| Processamento | PyTorch DataLoader / Batch Processing |

---

## 🧱 Componentes Principais

### PyTorch

Utilizado para:

- Processamento dos embeddings;
- Treinamento do MLP;
- DataLoader;
- Otimização com Adam;
- Função de perda MSE.

### Transformers

Utilizado para:

- Tokenização;
- Inferência do DistilBERT;
- Geração de embeddings contextualizados.

### NetworkX

Utilizado para:

- Construção do grafo;
- Relação entre produtos;
- Análise das conexões;
- Visualização.

### scikit-learn

Utilizado para codificação dos IDs dos produtos em índices numéricos.

### NumPy e pandas

Utilizados para:

- Manipulação dos dados;
- Construção do dataset;
- Processamento numérico.

---

## 🖼️ Evidências

<p align="center"><a href="Captura%20de%20tela%202025-08-22%20171337.jpg"><img src="Captura%20de%20tela%202025-08-22%20171337.jpg" width="100%" alt="Captura de tela do notebook"></a><br><sub>Captura de tela da execução (22/08/2025)</sub></p>

---

## 🚀 Aplicações — Casos de Uso

#### Product Recommendation

Recomendação de produtos baseada em similaridade semântica.

#### Review Intelligence

Transformação de reviews em representações vetoriais para análise.

#### Semantic Product Similarity

Identificação de produtos semanticamente relacionados.

#### Graph-Based Recommendation

Utilização de relações entre produtos para enriquecer sistemas de recomendação.

#### Offline ML Pipeline

Experimentação de um sistema completo sem dependência de serviços externos.

---

## 🎓 O que este projeto demonstra

- NLP;
- Embeddings;
- DistilBERT;
- Deep Learning;
- PyTorch;
- Recommendation Systems;
- Semantic Similarity;
- Graph Analysis;
- NetworkX;
- MLP;
- Batch Processing;
- DataLoader;
- Feature Engineering;
- Machine Learning;
- Data Pipeline;
- Arquitetura modular.

---

## 🗺️ Roadmap

**F1 — Pipeline offline** ✅ Concluída — dataset local, embeddings DistilBERT em batches, grafo NetworkX, features médias, MLP em PyTorch e recomendação Top 3 em `grafonlp.ipynb`.

**F2 — Avaliação com dados reais** ⏳ Planejada — datasets reais e métricas Precision@K, Recall@K e NDCG (listadas em Próximos Passos).

**F3 — Modelos e serviço** ⏳ Planejada — collaborative filtering / híbrido, GNN, fine-tuning, vector database, API de recomendação e deploy em cloud (itens de Próximos Passos).

---

## 🔮 Próximos Passos — Melhorias Futuras

- Utilização de datasets reais;
- Avaliação com métricas como Precision@K, Recall@K e NDCG;
- Collaborative Filtering;
- Hybrid Recommendation;
- Graph Neural Networks;
- Fine-tuning do modelo NLP;
- Embeddings especializados por domínio;
- Vector Database;
- API de recomendação;
- Dashboard;
- Online inference;
- Pipeline distribuído;
- Deployment em AWS SageMaker;
- Integração com AWS Bedrock;
- Monitoramento de performance;
- Feedback loop;
- Re-ranking dos resultados.

---

## ▶️ Como rodar localmente

### Requisitos

- Python;
- PyTorch;
- Transformers;
- NetworkX;
- scikit-learn;
- NumPy;
- pandas;
- Matplotlib.

### Instalação

```bash
pip install torch transformers networkx scikit-learn numpy pandas matplotlib
```

### Execução

Execute o script ou notebook principal do repositório conforme a estrutura disponível.

O notebook principal é [`grafonlp.ipynb`](grafonlp.ipynb):

```bash
jupyter notebook grafonlp.ipynb
```

O fluxo esperado é:

```mermaid
flowchart LR
    s1["Criar dataset"] --> s2["Gerar embeddings"] --> s3["Construir grafo"] --> s4["Calcular features"]
    s4 --> s5["Treinar MLP"] --> s6["Executar recomendação"] --> s7["Visualizar resultados"]
```

---

## 📁 Estrutura do repositório

```text
Recomendacao-de-produtos-NLP_Grafo/
├── grafonlp.ipynb                          # notebook com o pipeline completo
├── Captura de tela 2025-08-22 171337.jpg   # captura da execução
└── README.md
```

Estrutura conceitual do pipeline:

```mermaid
flowchart LR
    d["Data"] --> n["NLP"] --> e["Embeddings"] --> g["Graph"] --> af["Aggregated Features"]
    af --> m["MLP"] --> p["Prediction"] --> r["Recommendation"]
```

---

## ⚠️ Limitações

- O dataset atual é sintético;
- O número de produtos e reviews é reduzido;
- A recomendação utiliza similaridade semântica como principal critério;
- O MLP trabalha com uma quantidade limitada de exemplos;
- O sistema não possui feedback contínuo de usuários;
- Não há atualmente avaliação de recomendação em larga escala;
- O pipeline não representa uma plataforma de recomendação em produção.

---

## Status

🟢 **Concluído**

A implementação atual contempla:

- ✅ Dataset local;
- ✅ Processamento de reviews;
- ✅ Embeddings com DistilBERT;
- ✅ Batch Processing;
- ✅ Construção de grafo com NetworkX;
- ✅ Similaridade semântica;
- ✅ Embeddings médios por produto;
- ✅ Ratings médios;
- ✅ MLP em PyTorch;
- ✅ Treinamento com DataLoader;
- ✅ Adam + MSE;
- ✅ Função de recomendação;
- ✅ Top 3 produtos;
- ✅ Visualização do grafo;
- ✅ Pipeline totalmente offline.

O projeto permanece como uma demonstração prática da integração entre **NLP, Machine Learning, análise de grafos e sistemas de recomendação**, com estrutura preparada para adaptação a datasets reais e futuras implementações em cloud.

---

## 🤖 Autor

**Yuri Fernando Dubbern**

Engenharia Elétrica · Ciência da Computação · Inteligência Artificial ·
Sistemas Embarcados · Projeto de Hardware · Pesquisa e Desenvolvimento

[LinkedIn](https://www.linkedin.com/in/yuridubbern) · [GitHub](https://github.com/Yuri-Fernando) · [Lattes](http://lattes.cnpq.br/7151392692642166) · [Linktree](https://linktr.ee/yuri.f.dubbern)

---

## Licença

MIT — ver [LICENSE](LICENSE).
