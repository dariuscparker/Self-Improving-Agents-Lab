"""Execute the active WebShop notebooks in fresh kernels with simulated inference."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient

REACT = Path(__file__).resolve().parents[1] / "03_react"
LOCAL_NOTEBOOK = "03_react_webshop_exp_local_model.ipynb"
NOTEBOOKS = ("03_react_webshop_eda.ipynb", LOCAL_NOTEBOOK)


def run():
    """Exercise both notebooks using cached or public data and no GPU."""
    with TemporaryDirectory() as directory:
        copy = Path(directory) / REACT.name
        shutil.copytree(REACT, copy, ignore=shutil.ignore_patterns(
            "__pycache__", ".ipynb_checkpoints", ".env", "results", "react_webshop_results",
        ))

        for name in NOTEBOOKS:
            notebook = nbformat.read(copy / name, as_version=4)
            nbformat.validate(notebook)
            for cell in notebook.cells:
                if cell.cell_type != "code":
                    continue
                if name == LOCAL_NOTEBOOK and cell.id == "experiment-setup":
                    # Inject a deterministic client before setup. The real simulator and runner still execute.
                    cell.source = """
import json
import re
from os import environ
from types import SimpleNamespace

environ["WEBSHOP_CHECKPOINT_DIR"] = str(Path.cwd() / "results" / "test")

def simulate_reply(**request):
    system, user = (message["content"] for message in request["messages"])
    if user.startswith("{"):
        listing = json.loads(user)["candidates"][0]
        text = json.dumps({"asin": listing["asin"], "options": {}})
    else:
        page = user.rsplit("Observation: ", 1)[-1]
        listings = re.findall(r"(?m)^\\[([A-Z0-9]+)\\] ", page)
        if "[Buy Now]" in page:
            action = "click[Buy Now]"
        elif listings:
            action = f"click[{listings[0]}]"
        else:
            action = "search[shirt]"
        thought = "Thought: Check the visible listing.\\n" if "write one short Thought:" in system else ""
        text = thought + f"Action: {action}"
    usage = SimpleNamespace(total_tokens=15, prompt_tokens=10, completion_tokens=5)
    return SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

def simulated_client():
    return SimpleNamespace(close=lambda: None, chat=SimpleNamespace(
        completions=SimpleNamespace(create=simulate_reply),
    ))

""" + cell.source.replace("dataset=dataset,", "dataset=dataset, client_factory=simulated_client,")
                compile(cell.source, name, "exec")
            if name == LOCAL_NOTEBOOK:
                notebook.cells.append(nbformat.v4.new_code_cell("""
assert list(experiment.episodes) == ["Reason-only", "Act", "ReAct"]
assert all(len(rows) == TOTAL_REQUESTS for rows in experiment.episodes.values())
assert {frozenset(rows["id"]) for rows in experiment.episodes.values()} == {
    frozenset(task["id"] for tasks in experiment.evaluation_sets.values() for task in tasks)
}
assert all(rows["status"].eq("finished").all() for rows in experiment.episodes.values())
assert experiment.local_model.config["results_limit"] == RESULTS_LIMIT
assert experiment.local_model.config["max_steps"] == MAX_STEPS
assert experiment.local_model.config["search_features"] == list(SEARCH_FEATURES)
assert experiment.local_model.config["reward_policy"] == results_io.REWARD_POLICY

def fail_if_rescored():
    raise AssertionError("A completed checkpoint should not start inference.")

experiment.client_factory = fail_if_rescored
for method in experiment.episodes:
    experiment.evaluate(method, show_summary=False)
"""))
            NotebookClient(
                notebook, timeout=120, kernel_name="python3",
                resources={"metadata": {"path": str(copy)}},
            ).execute()
            print(f"Passed {name}")


if __name__ == "__main__":
    run()
