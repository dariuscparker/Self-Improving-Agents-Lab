# ReAct with WebShop

[Part 1: WebShop EDA](03_react_webshop_eda.ipynb) explores the dataset, identifies the human validation set, generates synthetic requests, and explains the shopping environment. [Part 2: WebShop experiment](03_react_webshop_exp_local_model.ipynb) uses the same task pool to compare Reason-only, Act-only, and ReAct. The [original Gemini notebook](../../../03_react_webshop_exp.ipynb) is kept at the project root.

For Jupyter or VS Code, install dependencies with `python -m pip install -r requirements.txt` from this folder, then run either notebook from this directory. Both notebooks cache the three WebShop JSON files under `03_react/data/` when the checkout is visible. Subsequent runs download only missing files.

Keep both notebooks, [`helpers.py`](helpers.py), [`webshopenv.py`](webshopenv.py), [`webshop_results.py`](webshop_results.py), and [`webshop_setup.py`](webshop_setup.py) together in `03_react`. The simulator defines search, clicks, and scoring. The shared helpers handle data preparation, notebook setup, agent prompts, and model evaluation.

Each notebook starts with a checkout cell. It uses a local checkout or fetches the branch in `REPO_BRANCH` into the runtime. A remote kernel needs a published branch containing the files used by the notebook. The data-download cell runs next.

Part 1 and the default local Qwen run in Part 2 require no model API key. For Part 2, select a Colab GPU runtime. Qwen3.6-27B uses about 12.4 GB of quantized weights and targets a 16 GB T4. Both use the same cached data and simulator. Part 2 uses one experiment runner for local and hosted models.

For a live run, use [`.env.example`](.env.example) as a template for a `.env` in this directory or the repository root. The default homework sample runs the same 20 synthetic and 5 human-written requests per agent. That makes 75 held-out episodes. It demonstrates the workflow, and the scores may vary with the chosen requests.

```bash
python3 webshop_results.py --provider gemini --mode sample
```

The nested modes are `debug` (5), `sample` (25), `extended` (50), and `full` (213) requests per agent. Larger modes reuse completed episodes from smaller modes with the same model and settings. The runner also saves one development trace per agent.

The runner keeps completed episodes in a local SQLite checkpoint and retries provider errors when you resume. It exports a manifest with task IDs and checksums, a scores CSV, and gzip-compressed JSONL traces. Keep the checkpoint directory to resume an interrupted run.

Live requests start at least 6.1 seconds apart by default. If the provider returns HTTP 429, all workers pause for the time specified by `Retry-After`, or 60 seconds when the header is missing. Pass `--request-interval 10` to the command-line runner to increase the normal gap. Saved latency includes pacing and retries.

In Part 1, enable `RUN_LIVE_EXAMPLE` to try one request and choose one provider with `DEMO_PROVIDER`. Gemini is the default.

In Part 2, set `TOTAL_REQUESTS` and `HUMAN_REQUESTS` to choose the sample. Use `MODEL_PROVIDER = "local"` for Qwen or select a hosted provider for all three agents. Running the notebook resumes missing episodes automatically. Hosted runs can reuse the existing checkpoint when the provider and model match. Run the notebook and command-line runner one at a time.

| `MODEL_PROVIDER` | Key in `.env` |
| --- | --- |
| `gemini` | `GEMINI_API_KEY` |
| `openai` | `OPENAI_API_KEY` |
| `groq` | `GROQ_API_KEY` |

[Product catalog field reference](product_catalog_fields.md) · [ReAct paper](https://arxiv.org/abs/2210.03629) · [WebShop](https://github.com/princeton-nlp/WebShop)
