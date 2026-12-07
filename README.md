# LangGraph Journey

A hands-on learning log for LangChain and LangGraph: small, self-contained scripts that each show one concept, from calling an LLM to comparing text with embeddings.

## Project structure

```
langgraph-journey/
├── LLMs/
│   └── llm_demo.py                  # Plain text-completion LLM (OpenAI)
├── ChatModels/
│   ├── chatmodel_openai.py          # ChatOpenAI (gpt-4o-mini)
│   ├── chatmodel_anthropic.py       # ChatAnthropic (Claude)
│   └── chatmodel_huggingface.py     # ChatHuggingFace via the HF Inference API
├── EmbeddedModels/
│   ├── embedding_openai.py          # Embed one query with OpenAI
│   ├── embedding_openai_docs.py     # Embed a list of documents with OpenAI
│   ├── embedding_hf_local.py        # Embed documents with a local HF model
│   └── document_similarity.py       # Semantic search with cosine similarity
├── main.py                          # Prints the installed LangChain version
├── requirements.txt
└── .env.example                     # Template for API keys
```

## Setup

**1. Create and activate a virtual environment** (Python 3.12):

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**2. Install dependencies:**

```bash
pip install -r requirements.txt
```

**3. Add your API keys.** Copy the template and fill in the keys you need:

```bash
cp .env.example .env
```

| Variable            | Used by                                      |
|---------------------|----------------------------------------------|
| `OPENAI_API_KEY`    | `LLMs/`, `chatmodel_openai.py`, OpenAI embeddings |
| `ANTHROPIC_API_KEY` | `chatmodel_anthropic.py`                     |
| `HF_TOKEN`          | `chatmodel_huggingface.py`                   |
| `GOOGLE_API_KEY`    | Gemini (not used by any script yet)          |

`.env` is in `.gitignore`, so your keys are never committed.

**4. Check the install:**

```bash
python main.py
```

## Running the examples

Run any script from the project root:

```bash
python ChatModels/chatmodel_openai.py
python EmbeddedModels/document_similarity.py
```

## What each section covers

### LLMs vs. chat models

- **LLMs** (`LLMs/`) take a string and return a string. This is the older text-completion style.
- **Chat models** (`ChatModels/`) take a list of messages and return an `AIMessage`. Read the text with `result.content`. Most current models, and most LangChain and LangGraph features, use this style.

Things to try in `chatmodel_openai.py`:
- `temperature`: 0 gives predictable output, higher values give more creative output.
- `max_completion_tokens`: limits the reply length. At `10` the poem gets cut off.

### Embeddings

An embedding turns text into a list of numbers (a vector) that captures its meaning. Texts with similar meanings get vectors that point in similar directions.

| Script                     | Model                           | Runs where | Vector size |
|----------------------------|---------------------------------|------------|-------------|
| `embedding_openai.py`      | `text-embedding-3-small`        | OpenAI API | 1536 (default) |
| `embedding_openai_docs.py` | `text-embedding-3-small`        | OpenAI API | 1536 (default) |
| `embedding_hf_local.py`    | `sentence-transformers/all-MiniLM-L6-v2` | Your machine, free | 384 (fixed) |

- `embed_query(text)` embeds a single string.
- `embed_documents([...])` embeds a list and returns one vector per item.

### Document similarity (semantic search)

`document_similarity.py` embeds five sentences about cricketers and a query, then uses **cosine similarity** to find the closest match. This is the core idea behind retrieval in RAG.

```python
similarity_scores = cosine_similarity([query_embedding], document_embeddings)[0]
index, score = max(enumerate(similarity_scores), key=lambda x: x[1])
```

Compare the scores with each other rather than reading them on their own. With OpenAI embeddings, a good match often scores only 0.4 to 0.6. What matters is which document ranks highest and by how much.

## Notes and gotchas

**`dimensions` only works with OpenAI's `text-embedding-3` models.**
- `HuggingFaceEmbeddings` rejects it with `Extra inputs are not permitted`. A local model's vector size is fixed, so choose a different model to get a different size.
- Very small values hurt accuracy. With `dimensions=32`, `document_similarity.py` ranked *MS Dhoni* above *Sachin Tendulkar* for the query "Tell me about Sachin Tendulkar?". With the default 1536 dimensions, Sachin came first, at 0.57 against 0.38. Use 256 or more, or leave the default.

**Where Hugging Face models are downloaded.**
- By default, local models are cached in `~/.cache/huggingface/hub/`.
- `embedding_hf_local.py` sets `cache_folder` to `~/Downloads/hf_models`, which is easy to find and delete. All-MiniLM-L6-v2 is about 90 MB.
- To move the cache for every model, set `HF_HOME` instead.

**`np.float64(0.567)` in printed output.**
- NumPy 2.x shows the type when a number is printed inside a list or tuple. The value is still an ordinary number.
- Use `float(x)` or `round(float(x), 3)` for clean output.

**Import order (Ruff `I001`).**
- Group imports as standard library, then third-party, then local, with no blank lines inside a group.
- Within a group, put `import x` lines before `from x import y` lines.
- `ruff check --fix` or VS Code's **Organize Imports** (Shift+Alt+O) does this for you.

## Roadmap

- [x] LLMs and chat models (OpenAI, Anthropic, Hugging Face)
- [x] Embeddings (OpenAI and local Hugging Face)
- [x] Semantic similarity search
- [ ] Prompts and prompt templates
- [ ] Structured output
- [ ] Chains
- [ ] RAG: document loaders, text splitters, vector stores, retrievers
- [ ] LangGraph: state, nodes, edges and agents
