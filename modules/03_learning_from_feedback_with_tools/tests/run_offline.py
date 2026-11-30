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
                    # Exercise the real agent and checkpoint code with a deterministic client.
                    cell.source += """
from types import SimpleNamespace
import os

# Keep the smoke test entirely in its temporary notebook checkout.
os.environ["WEBSHOP_CHECKPOINT_DIR"] = str(Path.cwd() / "results" / "test")

def simulated_reply(**request):
    system = request["messages"][0]["content"]
    text = '{}' if system.startswith('Choose a product') else 'Action: search[unfindableproduct]'
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])

def simulated_client():
    return SimpleNamespace(
        close=lambda: None,
        chat=SimpleNamespace(completions=SimpleNamespace(create=simulated_reply)),
    )

experiment = results_io.WebShopExperiment(
    total_requests=TOTAL_REQUESTS, human_requests=HUMAN_REQUESTS, model=LOCAL_MODEL_URL,
    max_steps=MAX_STEPS, client_factory=simulated_client,
)
"""
                compile(cell.source, name, "exec")
            if name == LOCAL_NOTEBOOK:
                notebook.cells.append(nbformat.v4.new_code_cell(
                    "assert len(experiment.episodes) == 3\n"
                    "assert all(len(rows) == TOTAL_REQUESTS for rows in experiment.episodes.values())\n"
                    "assert len(list((experiment.local_model.run_dir / 'traces').glob('*.txt'))) == 3\n"
                ))
            NotebookClient(
                notebook, timeout=120, kernel_name="python3",
                resources={"metadata": {"path": str(copy)}},
            ).execute()
            print(f"Passed {name}")


if __name__ == "__main__":
    run()
