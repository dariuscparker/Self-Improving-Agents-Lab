"""Execute all study notebooks in fresh kernels, preserving the source notebooks."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import nbformat
from nbclient import NotebookClient

MODULE = Path(__file__).resolve().parents[1]
ROOT = MODULE.parents[1]
REACT = MODULE.relative_to(ROOT) / "03_react"
LOCAL_NOTEBOOK = "03_react_webshop_exp_local_model.ipynb"
GEMINI_NOTEBOOK = "03_react_webshop_exp.ipynb"
NOTEBOOKS = (REACT / "03_react_webshop_eda.ipynb", REACT / LOCAL_NOTEBOOK, Path(GEMINI_NOTEBOOK))


def run():
    """Execute temporary notebook copies using cached or public data and saved results."""
    with TemporaryDirectory() as directory:
        copy = Path(directory) / "study"
        # Copy the published exports while excluding private checkpoints and credentials.
        shutil.copytree(MODULE, copy / MODULE.relative_to(ROOT), ignore=shutil.ignore_patterns(
            "__pycache__", ".ipynb_checkpoints", ".env", "outputs", "react_webshop_results",
        ))
        shutil.copy2(ROOT / GEMINI_NOTEBOOK, copy / GEMINI_NOTEBOOK)

        for filename in NOTEBOOKS:
            path = copy / filename
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            for cell in notebook.cells:
                if cell.cell_type != "code":
                    continue
                # Check notebook wiring without starting the local model.
                if path.name == LOCAL_NOTEBOOK and cell.id == "experiment-setup":
                    cell.source += "\nexperiment.session.saved_only = True"
                compile(cell.source, str(filename), "exec")
            if path.name == GEMINI_NOTEBOOK:
                notebook.cells.append(nbformat.v4.new_code_cell(
                    "assert len(experiment.episodes) == 3\n"
                    "assert all(len(rows) == 25 for rows in experiment.episodes.values())"
                ))
            NotebookClient(
                notebook, timeout=120, kernel_name="python3",
                resources={"metadata": {"path": str(path.parent)}},
            ).execute()
            print(f"Passed {filename}")


if __name__ == "__main__":
    run()
