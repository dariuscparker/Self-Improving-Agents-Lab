"""Set up the shared WebShop modules and load the notebooks' cached data."""
from hashlib import sha256
from importlib import import_module, invalidate_caches
from importlib.util import find_spec
from pathlib import Path
from runpy import run_path
from shutil import which
import subprocess
import sys
from tempfile import mkdtemp

# The experiment notebook uses this revision to skip stale Colab checkouts.
EXPERIMENT_SETUP_VERSION = 2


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
        names += ('webshop_display', 'webshop_results')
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


def prepare_experiment_notebook(repo_url, branch, module_dir=None, *, staged_checkout=None):
    """Find or cache the matching checkout, then load its notebook setup."""
    cwd = Path.cwd()
    module = Path('modules/03_learning_from_feedback_with_tools/03_react')
    entry = Path('webshop_helpers/webshop_setup.py')
    project = 'Self-Improving-Agents-Lab'
    upstream = f'https://github.com/dariuscparker/{project}.git'
    checkouts = (cwd / project, cwd / f'{project}-webshop')
    if (repo_url, branch) != (upstream, 'main'):
        revision = sha256(f'{repo_url}@{branch}'.encode()).hexdigest()[:10]
        checkouts = (cwd / f'{project}-{revision}',)
    checkouts = (*checkouts, checkouts[-1].with_name(f'{checkouts[-1].name}-v{EXPERIMENT_SETUP_VERSION}'))

    folders = (Path(module_dir).expanduser(),) if module_dir else (
        cwd, cwd / '03_react', *(root / module for root in (cwd, *cwd.parents, *checkouts)),
        Path('/content'), Path('/content/03_react'),
    )
    for folder in folders:
        setup_file = folder / entry
        if setup_file.is_file():
            if setup_file.resolve() == Path(__file__).resolve():
                return load_experiment_notebook()
            setup = run_path(str(setup_file))
            if setup.get('EXPERIMENT_SETUP_VERSION') == EXPERIMENT_SETUP_VERSION:
                return setup['load_experiment_notebook']()
    if module_dir:
        raise ImportError(f'Load the matching {entry} under {folders[0]}.')

    checkout = next((path for path in checkouts if not path.exists()), None)
    checkout = checkout or Path(mkdtemp(prefix='webshop-', dir=cwd)) / project
    if staged_checkout is None:
        subprocess.run(['git', 'clone', '--depth', '1', '--branch', branch, repo_url, str(checkout)], check=True)
    else:
        Path(staged_checkout).rename(checkout)
    setup_file = checkout / module / entry
    if not setup_file.is_file():
        raise FileNotFoundError(f'{entry} is missing from branch {branch!r}. Load the matching 03_react checkout.')
    setup = run_path(str(setup_file))
    if setup.get('EXPERIMENT_SETUP_VERSION') != EXPERIMENT_SETUP_VERSION:
        raise ImportError('This checkout is older than the notebook. Load the matching 03_react/webshop_helpers folder.')
    return setup['load_experiment_notebook']()
