"""Execute all study notebooks in fresh kernels, preserving the source notebooks."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient

MODULE = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    "03_react/03_react_webshop_eda.ipynb",
    "03_react/03_react_webshop_exp.ipynb",
)


def run():
    """Execute both WebShop notebooks in temporary copies with model calls disabled."""
    with TemporaryDirectory() as directory:
        copy = Path(directory) / "study"
        # Keep local credentials and generated results outside the test copy.
        shutil.copytree(MODULE, copy, ignore=shutil.ignore_patterns(
            "__pycache__", ".ipynb_checkpoints", ".env", "outputs", "results", "react_webshop_results",
        ))
        for filename in NOTEBOOKS:
            path = copy / filename
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            for cell in notebook.cells:
                if cell.cell_type != "code":
                    continue
                # Use the test environment's dependencies and skip hosted evaluations.
                if cell.source.startswith("%pip"):
                    cell.source = "# Dependencies installed in the test environment."
                if cell.id == "experiment-settings" and path.name == "03_react_webshop_exp.ipynb":
                    cell.source = cell.source.replace("RUN_LIVE_DEMO = True", "RUN_LIVE_DEMO = False")
                    cell.source = cell.source.replace("RUN_LIVE_EVALUATION = True", "RUN_LIVE_EVALUATION = False")
                compile(cell.source, filename, "exec")
            NotebookClient(
                notebook, timeout=120, kernel_name="python3",
                resources={"metadata": {"path": str(path.parent)}},
            ).execute()
            print(f"Passed {filename}")


if __name__ == "__main__":
    run()
