# ReAct with WebShop

[Part 1: WebShop EDA](03_react_webshop_eda.ipynb) explores the product catalog, human-written requests, synthetic requests, and simulator. [Part 2: Local Qwen experiment](03_react_webshop_exp_local_model.ipynb) compares Reason-only, Act-only, and ReAct on the same requests.

Use a Colab GPU runtime for Part 2. It loads the pinned Qwen3.6-27B weights from Hugging Face and runs inference with llama.cpp. In Jupyter or VS Code, install the shared dependencies with `python -m pip install -r requirements.txt` from this folder. Both notebooks reuse the cached WebShop files under `data/` and download only missing files.

Each notebook finds the available checkout or fetches its configured branch for a remote kernel. The notebooks, data, and results stay in `03_react`. The shared Python modules live in `03_react/helpers/`:

- [webshop_setup.py](helpers/webshop_setup.py) loads the shared modules.
- [helpers.py](helpers/helpers.py) prepares requests and runs agent policies.
- [webshopenv.py](helpers/webshopenv.py) implements search, clicks, and scoring.
- [webshop_results.py](helpers/webshop_results.py) coordinates model loading, checkpoints, and result exports.
- [webshop_display.py](helpers/webshop_display.py) formats the progress and action panels.

## Use a local helper version in Colab

When your local helper changes are newer than the GitHub branch, upload the `03_react/helpers/` folder from the VS Code Explorer using **Upload to Colab**. Select the server running the notebook. Rerun setup once `/content/helpers/webshop_setup.py` exists. If you upload to a different directory, set `WEBSHOP_MODULE_DIR` to the remote directory that contains the `helpers/` folder. [Colab extension upload guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide#uploading-files-to-colab-servers)

## Local experiment results

Set `TOTAL_REQUESTS` and `HUMAN_REQUESTS` in Part 2. Each agent cell refreshes progress every 60 seconds and replaces its action panel after each episode.

New runs write to `results/local/<run-id>/`. The notebook prints the actual location. Existing runs can resume from their original checkpoint location.

- `checkpoint.sqlite3` saves each completed episode immediately.
- `traces/` contains a readable transcript for each agent.
- `episodes.jsonl.gz` contains saved actions, observations, and model replies for analysis.
- `scores.csv` and `manifest.json` record the scores and experiment settings.

Rerun the agent cell to resume an interrupted evaluation. For checkpoints that survive a Colab reset, set `WEBSHOP_CHECKPOINT_DIR` to a mounted persistent directory before running setup.

[Product catalog field reference](product_catalog_fields.md) · [ReAct paper](https://arxiv.org/abs/2210.03629) · [WebShop](https://github.com/princeton-nlp/WebShop)
