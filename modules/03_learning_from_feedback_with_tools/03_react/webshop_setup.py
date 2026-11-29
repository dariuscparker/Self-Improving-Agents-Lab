"""Set up the shared WebShop modules and load the notebooks' cached data."""
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from shutil import which
import subprocess
import sys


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
    names = ('webshopenv', 'helpers', 'webshop_results') if include_results else ('webshopenv', 'helpers')
    missing = [f'{name}.py' for name in names if not (folder / f'{name}.py').is_file()]
    if missing:
        raise ImportError(f'Update the WebShop checkout at {folder}. Missing: {", ".join(missing)}.')

    install_missing_packages('pandas', 'requests')
    folder_path = str(folder)
    if folder_path in sys.path:
        sys.path.remove(folder_path)
    sys.path.insert(0, folder_path)

    # A notebook for another module may have already imported a different helpers.py.
    for name in ('webshopenv', 'helpers', 'webshop_results'):
        loaded = sys.modules.get(name)
        if loaded is not None and Path(getattr(loaded, '__file__', '') or '').resolve() != folder / f'{name}.py':
            del sys.modules[name]
    webshop = import_module('helpers')
    if include_results:
        results = import_module('webshop_results')
        if not hasattr(results, 'WebShopExperiment'):
            raise ImportError(f'Update webshop_results.py at {folder} to run the experiment.')
        return webshop, results
    return webshop


def load_notebook_data(webshop):
    """Read the same three JSON files for both notebooks, fetching only missing files."""
    return webshop.load_webshop_raw(webshop.download_webshop_data())
