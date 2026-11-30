"""Execute the active WebShop notebooks in fresh kernels with live stages disabled."""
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
                    # Run All must stop short of every live stage.
                    cell.source += """
def fail_if_live(*args, **kwargs):
    raise AssertionError("Run All tried to start live inference.")

audit.run_live_smoke = fail_if_live
audit.run_development_comparison = fail_if_live
experiment.evaluate = fail_if_live
"""
                compile(cell.source, name, "exec")
            if name == LOCAL_NOTEBOOK:
                notebook.cells.append(nbformat.v4.new_code_cell(
                    "assert RUN_EXPERIMENT is None\n"
                    "assert not experiment.episodes\n"
                ))
                # Selecting smoke must work without any external checkpoint storage.
                settings = next(cell.source for cell in notebook.cells if cell.id == "dd181dd8")
                notebook.cells.append(nbformat.v4.new_code_cell(
                    'from os import environ\n'
                    'environ.pop("WEBSHOP_CHECKPOINT_DIR", None)\n'
                    + settings.replace('RUN_EXPERIMENT = None', 'RUN_EXPERIMENT = "smoke"')
                    + '\nassert CHECKPOINT_DIR == results_io.LOCAL_RESULTS_DIR.resolve()\n'
                ))
            NotebookClient(
                notebook, timeout=120, kernel_name="python3",
                resources={"metadata": {"path": str(copy)}},
            ).execute()
            print(f"Passed {name}")


if __name__ == "__main__":
    run()
