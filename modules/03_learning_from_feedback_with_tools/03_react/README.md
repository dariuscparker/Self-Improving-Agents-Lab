# ReAct with WebShop

[Part 1: WebShop EDA](03_react_webshop_eda.ipynb) explores the product catalog, human-written requests, synthetic requests, and simulator. [Part 2: Local Qwen experiment](03_react_webshop_exp_local_model.ipynb) compares Act-only and ReAct on the same requests.

Use a Colab GPU runtime for Part 2. It loads the pinned Qwen3.6-27B weights from Hugging Face and runs inference with llama.cpp. In Jupyter or VS Code, install the shared dependencies with `python -m pip install -r requirements.txt` from this folder. Both notebooks reuse the cached WebShop files under `data/` and download only missing files.

Each notebook finds the available checkout or fetches its configured branch for a remote kernel. The notebooks, data, and results stay in `03_react`. The shared Python modules live in `03_react/webshop_helpers/`:

- [webshop_setup.py](webshop_helpers/webshop_setup.py) loads the shared modules.
- [helpers.py](webshop_helpers/helpers.py) prepares requests and runs agent policies.
- [webshopenv.py](webshop_helpers/webshopenv.py) implements search, clicks, and scoring.
- [webshop_results.py](webshop_helpers/webshop_results.py) coordinates model loading, checkpoints, and result exports.
- [webshop_display.py](webshop_helpers/webshop_display.py) formats the progress and action panels.

## Use a local helper version in Colab

When your local helper changes are newer than the GitHub branch, upload the `03_react/webshop_helpers/` folder from the VS Code Explorer using **Upload to Colab**. Select the server running the notebook. Rerun setup once `/content/webshop_helpers/webshop_setup.py` exists. If you upload to a different directory, set `WEBSHOP_MODULE_DIR` to the remote directory that contains the `webshop_helpers/` folder. [Colab extension upload guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide#uploading-files-to-colab-servers)

## Run the demonstration in Colab

Use the current notebook and `webshop_helpers/` from the same checkout. Connect to a Colab GPU and run Part 2 from top to bottom. The two evaluation cells start live Qwen inference on the same 20 requests (16 synthetic and four human-written). Both agents use the corrected reward, improved search, ten visible results, and a 15-action budget.

Each agent resumes from its saved checkpoint if the runtime still has the files. The notebook shows examples of how both agents use feedback, live episode progress, and a comparison of reward, success, actions, and tokens. [Colab extension guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)

### Earlier run and the one-shot baseline

Reason-only asks the model to choose a product and options once from listings that Python retrieved. Python then carries out the purchase, so the model never gets another decision based on shopping feedback. The interactive experiment gives Act-only and ReAct the same tools and observation loop so it can measure the effect of adding explicit reasoning.

The earlier 10-request, 25-action run is saved in the local `archived_notebooks/` directory. Its scores and checkpoints belong to the earlier configuration. The current prompts verify listing evidence and keep ReAct thoughts brief. Prompt changes use a separate checkpoint version. [Prompt audit and rationale](experiment_log.md#2026-11-29--act-only-and-react-prompt-audit)

### Reproduce from a fork

Open the notebook from a checkout of your fork to use its helpers. For a remote Colab kernel that needs to clone the fork, set `WEBSHOP_REPO_URL` to your fork URL in the kernel before setup, and set `WEBSHOP_REPO_BRANCH` if it differs from `main`. The model revision is pinned in the notebook, the request split is seeded, and the run manifest records task IDs, settings, and data and code hashes.

## Local experiment results

Each agent cell refreshes progress every 60 seconds and replaces its action panel after each episode.

New runs write to `results/local/<run-id>/`. The notebook prints the actual location. Existing runs can resume from their original checkpoint location.

- `checkpoint.sqlite3` saves each completed episode immediately.
- `traces/` contains a readable transcript for each agent.
- `episodes.jsonl.gz` contains saved actions, observations, and model replies for analysis.
- `scores.csv` and `manifest.json` record the scores and experiment settings.

Rerun the evaluation cell to resume an interrupted evaluation while the checkpoint is available. Download the checkpoint and exports before a runtime reset or deletion. If you have persistent storage, you can point `WEBSHOP_CHECKPOINT_DIR` there before setup.

[Product catalog field reference](product_catalog_fields.md) · [ReAct paper](https://arxiv.org/abs/2210.03629) · [WebShop](https://github.com/princeton-nlp/WebShop)
