# ChronoRAG

ChronoRAG is an adaptive and temporal retrieval-augmented generation (RAG) engine designed to use HydraDB.

Use Python 3.12 and uv. Install with `uv sync --locked --extra hydradb --extra dense --extra generation`. Run `uv run chronorag --help` or `uv run codeatlas --help`. Graph operations require a configured HydraDB server. Dense retrieval and generation require their pinned local model or tokenizer assets.

## Capabilities and goals

- Search documents using keywords, semantic similarity, and graph relationships.
- Track changing facts and retrieve historical information.
- Select retrieval strategies for each question.
- Produce cited answers or abstain when evidence is insufficient.
- Measure retrieval quality, latency, and usage with reproducible benchmarks.

## End goal

Build a reusable engine that gives AI applications relevant, traceable context from evolving information. CodeAtlas demonstrates it on pinned Python repository snapshots and their history.

The project is in early development. Ingestion and CLI retrieval support lexical, dense, hybrid, graph, and temporal queries. A rule-based planner executes bounded plans with inspectable traces. Evidence processing checks source provenance, time validity, and complete graph paths. The answer adapter uses Groq Free with `openai/gpt-oss-120b` and returns cited source quotes or abstention. Graph integration uses HydraDB 0.5.0. Dense search uses a local model and Qdrant. A small reproducible benchmark records retrieval quality, latency, usage, and failures. CodeAtlas ingests selected pinned Requests revisions, tracks static module and symbol relationships, and returns citations to original file spans. Development answer runs can export source-backed human review worksheets. A real-source development answer assessment is complete and shows substantial answer-quality gaps. Broad quality evaluation, live repository connectors, APIs, and a UI remain planned.
