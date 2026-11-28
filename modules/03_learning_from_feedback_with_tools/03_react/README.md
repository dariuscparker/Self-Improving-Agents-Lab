# ReAct with WebShop

[Part 1: WebShop EDA](03_react_webshop_eda.ipynb) explores the catalog, product metadata, and human-written requests. [Part 2: WebShop experiment](03_react_webshop_exp.ipynb) prepares task splits and compares agents in the local simulator.

For Jupyter or VS Code, install dependencies with `python -m pip install -r requirements.txt` from this folder, then run either notebook from this directory. Both notebooks cache the three WebShop JSON files under `03_react/data/` when the checkout is visible. Subsequent runs download only missing files.

Keep both notebooks and `helpers.py` side by side in `03_react`. Each notebook starts with a checkout cell. It reuses a compatible local helper or fetches the branch in `REPO_BRANCH` into the runtime. For a standalone run, that branch must contain the helper version used by the notebook. The data-download cell runs next and caches the JSON files in the checkout’s `03_react/data/`.

The data exploration, task setup, and development check run without an API key. For hosted evaluation, use [`.env.example`](.env.example) as a template for a `.env` in this directory or the repository root. Fill in the key for the provider you want to use. In Part 2, set `MODEL_PROVIDER` to that provider, enter its model ID in `MODEL_NAME`, and run the live development example. The example runs when `RUN_LIVE_DEMO` is enabled. Set `RUN_LIVE_EVALUATION` separately to run the full held-out comparison. The selected provider determines which key the notebook reads.

| `MODEL_PROVIDER` | Key in `.env` |
| --- | --- |
| `gemini` | `GEMINI_API_KEY` |
| `openai` | `OPENAI_API_KEY` |
| `groq` | `GROQ_API_KEY` |

[Product catalog field reference](product_catalog_fields.md) · [ReAct paper](https://arxiv.org/abs/2210.03629) · [WebShop](https://github.com/princeton-nlp/WebShop)
