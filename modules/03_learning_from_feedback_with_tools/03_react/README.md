# ReAct with WebShop

[Part 1](03_react_webshop_eda.ipynb) explores the catalog and shopping simulator. [Part 2](03_react_webshop_exp.ipynb) compares Act-only, ReAct, and a rule-based Python shopper on the same 20 requests. The two model-based agents use local Qwen3.6-27B Q5_K_M.

## Run in Colab

1. Open Part 2 and select an **L4 GPU**. In VS Code, choose **Select Kernel → Colab → New Colab Server → L4**. [Colab extension guide](https://github.com/googlecolab/colab-vscode/wiki/User-Guide)
2. Run all cells. Setup finds the project or fetches its GitHub branch, then loads the three WebShop data files. The GPU check reports free VRAM. The first evaluation cell downloads the pinned weights and starts llama.cpp. [Model weights](https://huggingface.co/unsloth/Qwen3.6-27B-GGUF/blob/82d411acf4a06cfb8d9b073a5211bf410bfc29bf/Qwen3.6-27B-Q5_K_M.gguf)
3. If a run stops, rerun that agent’s cell in the same runtime to resume. The notebook prints the run directory under `results/local/`, which holds the checkpoint, scores, and traces. Download that directory before replacing the runtime if you want to keep the results.

If you uploaded a local copy of `webshop_helpers/`, set `WEBSHOP_MODULE_DIR` to its parent in the kernel, such as `/content`. A standalone runtime can use a fork through `WEBSHOP_REPO_URL` and `WEBSHOP_REPO_BRANCH`.

## Where the code lives

- [helpers.py](webshop_helpers/helpers.py) loads the data, prepares the requests, and runs the agent policies.
- [webshopenv.py](webshop_helpers/webshopenv.py) handles search, clicks, and scoring.
- [shopping_rules.py](webshop_helpers/shopping_rules.py) implements the rule-based shopper.
- [webshop_results.py](webshop_helpers/webshop_results.py) starts the model, saves checkpoints, and displays the results.

[Product catalog fields](product_catalog_fields.md) · [ReAct paper](https://arxiv.org/abs/2210.03629) · [WebShop](https://github.com/princeton-nlp/WebShop)
