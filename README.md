# ChronoRAG

ChronoRAG is an adaptive and temporal retrieval-augmented generation (RAG) engine designed to use HydraDB.

## Planned capabilities

- Search documents using keywords, semantic similarity, and graph relationships.
- Track changing facts and retrieve historical information.
- Select retrieval strategies for each question.
- Produce cited answers or abstain when evidence is insufficient.
- Measure retrieval quality, latency, and cost.

## End goal

Build a reusable engine that gives AI applications relevant, traceable context from evolving information. CodeAtlas will demonstrate it on software repositories and their history.

The project is in early development. Ingestion and CLI retrieval support lexical, dense, hybrid, graph, and temporal queries. A rule-based planner selects a strategy and executes bounded plans with inspectable traces. Graph integration uses HydraDB 0.5.0. Dense search uses a local model and Qdrant. Temporal queries require dated facts or report unknown dates. Answer generation and quality evaluation are planned.
