# RAG Pipeline — Learning Project

## Purpose

This repo exists to learn how a RAG (Retrieval-Augmented Generation) pipeline works, step by step, using notebooks and approaches given by my mentor. **The goal is understanding, not a finished product.** Do not build ahead, do not auto-chain steps, and do not implement anything I haven't explicitly asked for in the current session — even if it seems like an obvious next step.

If any of my instructions in a session would cause you to skip understanding, jump ahead in the block order below, or implement end-to-end search before I've built and understood each piece, **stop and flag it** before proceeding. Say plainly: "this looks like it's skipping block X" or "this collapses two blocks into one" — then let me decide whether to course-correct or intentionally proceed.

## Block order (build in this sequence, one block per session/request)

1. **Ingestion** — loading raw documents/data
2. **Chunking** — splitting documents into retrievable pieces
3. **Embedding** — converting chunks into vectors
4. **Vector store** — storing and indexing embeddings
5. **Retrieval** — querying the vector store for relevant chunks
6. **UI (chatbot interface, Streamlit)** — built LAST, after retrieval works and is understood standalone

Do not scaffold later blocks (especially the UI) "for convenience" while working on an earlier block. Each block should be usable and testable on its own before the next one is started.

## Notebooks

My mentor gave me a notebook per step, often with multiple alternative approaches for that step (e.g. different chunking strategies, different embedding methods). These live in:

```
notebooks/
  01_ingestion_and_chunking_langchain
  02_ingestion_and_chunking_llamaindex
  03_embedding/
  04_vector_store_and_retrieval
```

Before implementing a block, check the corresponding `notebooks/0X_*/` folder for the reference notebook. If it's not there yet, ask me for it rather than implementing the step from general knowledge — the point is to reproduce and understand *my mentor's specific approach*, not a generic RAG tutorial implementation.

## Multiple approaches per step

Since each notebook may contain more than one approach (e.g. fixed-size vs. recursive vs. semantic chunking), build each block so approaches are **swappable and comparable**, not hardcoded to a single choice. A simple pattern: one interface/function signature per block, with each approach as a separate, independently callable implementation (e.g. `chunkers/fixed_size.py`, `chunkers/recursive.py`), rather than one implementation that gets overwritten each time we try something new.

## Extensibility

This repo should stay reusable beyond the chatbot, both now and later:

- **Pipeline code independent of the UI.** Ingestion, chunking, embedding, vector store, and retrieval code in `src/` must not import or depend on Streamlit or anything UI-specific. They should be plain, callable Python so they can be reused by something other than the chatbot later (another script, another interface, another use case built on the same pipeline).
- **UI built for more than one tab.** When the UI block is eventually built, structure it so the chatbot is one tab/view within a small multi-tab shell, not a single monolithic app — leaving room to add other views later (e.g. a retrieval debugger, an ingestion status view) without a rewrite.

This is a design principle to apply *when each relevant block is actually built* — it is not permission to scaffold tabs, a UI shell, or extra views now. If a request during an earlier block starts building toward this extensibility instead of just the block at hand, flag it per the rule at the top of this file.

## Explanation requirement

For every block, alongside the code, explain:

- What it does and why, in plain terms
- What tradeoffs this specific approach makes
- How it would differ if we used one of the other approaches from the notebook

Don't just hand back working code silently — this is a teaching artifact, not a deliverable.

## Verification per block

Each block should include a lightweight, runnable way to sanity-check its output in isolation before moving on — e.g. print/inspect chunk boundaries and counts, embedding shapes and a similarity sanity check, retrieval results for a sample query. Prefer a small script or notebook cell over silent success.

## Tech stack

- Python
- UI: Streamlit (chatbot-style chat interface) — last block only
- Vector DB / embedding model: not yet decided — to be chosen per notebook when we reach that block, not pre-selected

## Repo structure

```
RAG_Pipeline_Based_Search/
  CLAUDE.md
  notebooks/          # mentor's reference notebooks, one folder per block
  src/                # implementation code, one folder per block, mirrors notebooks/
  README.md
```
