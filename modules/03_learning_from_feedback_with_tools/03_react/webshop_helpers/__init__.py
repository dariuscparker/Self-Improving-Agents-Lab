"""Set up the shared WebShop modules and load the notebooks' cached data."""
from importlib import import_module, invalidate_caches
from importlib.util import find_spec
from pathlib import Path
from shutil import which
import subprocess
import sys

# The experiment notebook uses this revision to skip stale Colab checkouts.
NOTEBOOK_SETUP_VERSION = 3
CHECKOUT_RULES_SETUP_VERSION = 2


def install_missing_packages(*packages, cmake=False):
    """Install only the Python packages or build tool absent from the kernel."""
    missing = [name for name in packages if find_spec(name) is None]
    if cmake and which('cmake') is None:
        missing.append('cmake')
    if missing:
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *missing], check=True)


def load_notebook_modules(*, include_results=False):
    """Import the modules beside this file, including the runner when requested."""
    folder = Path(__file__).resolve().parent
    names = ('webshopenv', 'helpers')
    if include_results:
        names += ('webshop_results',)
    missing = [f'{name}.py' for name in names if not (folder / f'{name}.py').is_file()]
    if missing:
        raise ImportError(f'Update the WebShop checkout at {folder}. Missing: {", ".join(missing)}.')

    install_missing_packages('pandas', 'requests', 'matplotlib')
    module_path = str(folder.parent)
    if module_path in sys.path:
        sys.path.remove(module_path)
    sys.path.insert(0, module_path)

    # Reload only this package when the setup cell is rerun after a helper update.
    invalidate_caches()
    for name in list(sys.modules):
        if name == 'webshop_helpers' or name.startswith('webshop_helpers.'):
            del sys.modules[name]

    webshop = import_module('webshop_helpers.helpers')
    if include_results:
        results = import_module('webshop_helpers.webshop_results')
        if not hasattr(results, 'WebShopExperiment'):
            raise ImportError(f'Update webshop_results.py at {folder} to run the experiment.')
        return webshop, results
    return webshop


def load_notebook_data(webshop):
    """Read the same three JSON files for both notebooks, fetching only missing files."""
    return webshop.load_webshop_raw(webshop.download_webshop_data())


def load_experiment_notebook():
    """Load the teaching notebook's modules and cached WebShop data together."""
    webshop, results = load_notebook_modules(include_results=True)
    if not all(hasattr(results, name) for name in ('check_local_gpu', 'INTERACTIVE_METHODS')):
        raise ImportError(f'Upload the complete webshop_helpers folder. The results helper at {results.__file__} is older than the setup helper.')
    print(f'WebShop setup: {Path(__file__).resolve()}')
    return webshop, results, load_notebook_data(webshop)
