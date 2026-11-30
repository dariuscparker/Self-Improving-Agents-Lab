# Learning from Feedback with Tools and Code

- [Part 1: WebShop EDA](03_react/03_react_webshop_eda.ipynb) explores the data, identifies the validation set, generates synthetic requests, and explains the local shopping simulator.
- [Part 2: WebShop Experiment](03_react/03_react_webshop_exp_local_model.ipynb) compares Reason-only, Act-only, and ReAct in that simulator.

Install the notebook dependencies from this directory with `python -m pip install -r requirements.txt`. Both notebooks start with a checkout cell that uses the local WebShop helper when available and fetches the published GitHub branch in a standalone runtime. The next cell downloads missing public dataset files.

Run `python tests/run_offline.py` from this directory to execute the EDA and local experiment notebooks in fresh kernels. This check can download public WebShop data. The experiment check uses simulated model responses. The [WebShop README](03_react/README.md) explains how to run the local experiment.

Planned follow-ups cover reinforcement learning from execution feedback and Constitutional AI.
