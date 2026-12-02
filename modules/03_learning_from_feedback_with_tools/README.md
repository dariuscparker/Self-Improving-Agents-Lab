# Learning from Feedback with Tools and Code

- [Part 1: WebShop EDA](03_react/03_react_webshop_eda.ipynb) explores the data, identifies the validation set, generates synthetic requests, and explains the local shopping simulator.
- [Part 2: WebShop Experiment](03_react/03_react_webshop_exp.ipynb) compares Act-only, ReAct, and a rule-based Python shopper on the same 20 requests in that simulator.

Install the notebook dependencies from this directory with `python -m pip install -r requirements.txt`. Both notebooks reuse the local helper package and data when available. Setup fetches the checkout and any missing data files in a standalone runtime.

The [WebShop README](03_react/README.md) explains the Colab setup, shared helpers, and saved results.

Planned follow-ups cover reinforcement learning from execution feedback and Constitutional AI.
