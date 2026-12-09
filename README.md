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

```text
Reviews
   ↓
DistilBERT
   ↓
Embeddings Semânticos
   ↓
Grafo de Produtos
   ↓
Features Médias
   ↓
MLP
   ↓
Predição de Ratings
   ↓
Similarity Search
   ↓
Top 3 Recomendações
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

```text
                    ┌─────────────────┐
                    │ Product Reviews │
                    └────────┬────────┘
                             │
                             ▼
                    ┌─────────────────┐
                    │    DistilBERT   │
                    │  NLP Embeddings  │
                    └────────┬────────┘
                             │
                    ┌────────┴────────┐
                    ▼                 ▼
            ┌──────────────┐   ┌───────────────┐
            │ Mean Product │   │   Similarity  │
            │  Embeddings  │   │     Graph     │
            └──────┬───────┘   └───────────────┘
                   │
                   ▼
              ┌─────────┐
              │   MLP   │
              │ PyTorch │
              └────┬────┘
                   │
                   ▼
             Predicted Rating
                   │
                   ▼
             Recommendation
                   │
                   ▼
              Top 3 Products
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

```text
10 Produtos
   ↓
5 Reviews por Produto
   ↓
Dataset Local
```

A utilização de dados locais permite executar todo o experimento sem depender de downloads externos de datasets.

---

## 2. Embeddings com DistilBERT

Cada review é processada utilizando **DistilBERT**.

O pipeline utiliza:

- `AutoTokenizer`;
- `AutoModel`.

As reviews são convertidas em embeddings contextualizados.

```text
Review
   ↓
AutoTokenizer
   ↓
DistilBERT
   ↓
Embedding
```

Os embeddings utilizados possuem **768 dimensões**.

---

## 3. Batch Processing

O processamento dos embeddings é realizado em batches para reduzir o consumo de memória e organizar o processamento de grandes volumes de texto.

```text
Reviews
   ↓
Batch 1
Batch 2
Batch 3
...
   ↓
Embeddings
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

```text
Product A ───── Product B
    │               │
    │               │
    └──── Product C ┘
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

```text
Review 1 ─┐
Review 2 ─┤
Review 3 ─┼──→ Mean Embedding
Review 4 ─┤
Review 5 ─┘
```

#### Rating médio

As notas das reviews também são agregadas:

```text
Ratings
   ↓
Average Rating
```

Essas informações formam a base para o treinamento do modelo preditivo.

---

## 7. MLP para Predição de Ratings

O projeto utiliza um **Multi-Layer Perceptron (MLP)** em PyTorch para mapear os embeddings médios dos produtos para suas respectivas notas médias.

```text
Mean Product Embedding
          ↓
         MLP
          ↓
    Predicted Rating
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

```text
Nova Review
    ↓
DistilBERT
    ↓
Embedding
    ↓
Cosine Similarity
    ↓
Embeddings dos Produtos
    ↓
Ranking
    ↓
Top 3 Produtos
```

A recomendação é baseada na proximidade semântica entre a review do usuário e os embeddings médios dos produtos.

---

## 🔎 Exemplo de Funcionamento

```text
Usuário:
"Produto confortável, boa qualidade e ótimo desempenho."

        ↓

Embedding da review

        ↓

Comparação com produtos

        ↓

Ranking por Similaridade

        ↓

Top 3 Produtos Recomendados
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

<p align="center"><a href="Captura%20de%20tela%202025-08-22%20171337.jpg"><img src="Captura%20de%20tela%202025-08-22%20171337.jpg" width="640" alt="Captura de tela do notebook"></a><br><sub>Captura de tela da execução (22/08/2025)</sub></p>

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

```text
Criar dataset
    ↓
Gerar embeddings
    ↓
Construir grafo
    ↓
Calcular features
    ↓
Treinar MLP
    ↓
Executar recomendação
    ↓
Visualizar resultados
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

```text
Data
 ↓
NLP
 ↓
Embeddings
 ↓
Graph
 ↓
Aggregated Features
 ↓
MLP
 ↓
Prediction
 ↓
Recommendation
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

Sem licença definida no repositório; todos os direitos reservados ao autor.
