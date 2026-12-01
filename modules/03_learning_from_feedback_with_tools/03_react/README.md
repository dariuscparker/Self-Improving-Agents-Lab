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

1. In VS Code, open Part 2 and choose **Select Kernel → Colab → New Colab Server**. Choose **A100**, then select that server’s Python kernel. [Colab extension guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)
2. Use the notebook and helpers from the same revision. If the helpers are local edits, upload the `webshop_helpers/` folder and set `WEBSHOP_MODULE_DIR` to its parent inside Colab, such as `/content`.
3. Leave `QUANTIZATION = "Q8_0"` and run all cells. The GPU check should print the assigned A100 and free VRAM. On the first evaluation cell, llama.cpp loads the model, allocates the 8,192-token context, and warms up. It prints remaining GPU memory and the allocation log path before scoring requests. The pinned weights use 28.6 GB of disk space. [Q8_0 weights](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/blob/82d411acf4a06cfb8d9b073a5211bf410bfc29bf/Qwen3.6-27B-Q8_0.gguf)
4. If Q8_0 fails with a GPU memory error on the A100, change `QUANTIZATION` to `"Q5_K_M"` and rerun from the settings cell. Use that setting for both agents. The fallback has its own checkpoint and the results print the model filename used. [Q5_K_M weights](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/blob/82d411acf4a06cfb8d9b073a5211bf410bfc29bf/Qwen3.6-27B-Q5_K_M.gguf)

Both agents use the same 20 requests (15 synthetic and five human-written), corrected reward, improved search, ten visible results, and 15-action budget. The notebook previews the prompts, displays recorded episodes, and compares scores, actions, tokens, and inference time. Rerunning an evaluation cell resumes its matching checkpoint while the runtime still has the files.

### Earlier run and the one-shot baseline

Reason-only asks the model to choose a product and options once from listings that Python retrieved. Python then carries out the purchase, so the model never gets another decision based on shopping feedback. The interactive experiment gives Act-only and ReAct the same tools and observation loop so it can measure the effect of adding explicit reasoning.

The earlier 10-request, 25-action run is saved in the local `archived_notebooks/` directory. Its scores and checkpoints belong to the earlier configuration. The current prompts verify listing evidence and keep ReAct thoughts brief. Prompt changes use a separate checkpoint version. [Prompt audit and rationale](experiment_log.md#2026-11-29--act-only-and-react-prompt-audit)

### Reproduce from a fork

Open the notebook from a checkout of your fork to use its helpers. For a remote Colab kernel that needs to clone the fork, set `WEBSHOP_REPO_URL` to your fork URL in the kernel before setup, and set `WEBSHOP_REPO_BRANCH` if it differs from `main`. The model revision is pinned in the notebook, the request split is seeded, and the run manifest records task IDs, settings, and data and code hashes.

## Local experiment results

Each agent cell refreshes progress during inference and displays a representative recorded episode after evaluation.

New runs write to `results/local/<run-id>/`. The notebook prints the actual location. Existing runs can resume from their original checkpoint location.

- `checkpoint.sqlite3` saves each completed episode immediately.
- `traces/` contains a readable transcript for each agent.
- `episodes.jsonl.gz` contains saved actions, observations, and model replies for analysis.
- `scores.csv` and `manifest.json` record the scores and experiment settings.

Rerun the evaluation cell to resume an interrupted evaluation while the checkpoint is available. Download the checkpoint and exports before a runtime reset or deletion. If you have persistent storage, you can point `WEBSHOP_CHECKPOINT_DIR` there before setup.

[Product catalog field reference](product_catalog_fields.md) · [ReAct paper](https://arxiv.org/abs/2210.03629) · [WebShop](https://github.com/princeton-nlp/WebShop)
