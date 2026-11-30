# Sample runs

Responses captured from a live `uvicorn` server with the **offline extractive baseline** (no LLM), to show the response shape and every path: answered with codes, answered from policy, refused before the LLM (off-corpus), refused at the retrieval gate (undocumented fact), partial after a tool timeout, and a malformed reply repaired (`OFFLINE_FAULT=malformed_once`).

The baseline only quotes sentences, so `01` misses N18.32 that a model would find. For the walkthrough, regenerate these with `LLM_BACKEND=openai`.
