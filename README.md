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

The project is in early development. Core contracts and ingestion are implemented. The ingestion lifecycle test passed against HydraDB 0.5.0. Retrieval and answer generation are planned.
