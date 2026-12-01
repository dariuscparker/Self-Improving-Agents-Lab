"""Run, checkpoint, and load the WebShop experiment results."""
from collections import Counter
from contextlib import closing, nullcontext, redirect_stdout
from contextvars import copy_context
import atexit
import gzip
import hashlib
from html import escape
from io import StringIO
import json
import os
from pathlib import Path
import platform
from random import Random
import re
from shutil import which
import signal
import socket
import sqlite3
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory, gettempdir
from threading import Event, Lock, Thread
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import pandas as pd
import requests

from . import helpers as webshop
from . import install_missing_packages
from .shopping_rules import CHECKOUT_RULES_VERSION, CheckoutCheckedEnv, shop_with_rules
from .webshopenv import SEARCH_FEATURES

SOURCE_DIR = Path(__file__).resolve().parent
MODULE_DIR = SOURCE_DIR.parent
LOCAL_RESULTS_DIR = MODULE_DIR / 'results' / 'local'
INTERACTIVE_METHODS = ('Act', 'ReAct')
AGENT_LABELS = {'Act': 'Act-only', 'ReAct': 'ReAct'}
RULE_METHODS = {'Python': 'Python only', 'Act + Python': 'Act-only + Python', 'ReAct + Python': 'ReAct + Python'}
_ACT_RULE_METHODS = ('Python', 'Act + Python')
_PUBLISHED_ACT_RULES_RUNNER = 'ab2ee4f7b53e929eed4318d273d9f85729f732ed67cf2a669535d69993cbd470'
# The new optional environment leaves the two original policies unchanged.
_BASELINE_HELPER_REVISION = (
    '577e932302fd62f3b7c43cce721f2e6225d5d3bbcb76f8844d3bd3bf67d60c49',
    'd48bdcbc68ca8c1193615a9a03f31332a4071a402bd35c4a0128d151a5a6a9b8',
)
REWARD_POLICY = 'confirmed-phrase-v3'
LOCAL_PROGRESS_INTERVAL = 60
DEVELOPMENT_COUNT = 20
SAMPLE_SYNTHETIC = 20
SAMPLE_HUMAN = 5
MAX_HUMAN = 13
MAX_REQUESTS = SAMPLE_SYNTHETIC + SAMPLE_HUMAN
CONFIG = {
    'max_steps': 12, 'results_limit': 5,
    'temperature': 0, 'max_output_tokens': 350, 'observation_chars': 1800,
}


def _load_request_pool(synthetic_count, dataset=None):
    """Prepare the shared catalog, practice request, and held-out requests."""
    if dataset is None:
        dataset = webshop.load_webshop_raw(webshop.download_webshop_data())
    products, attributes, instructions = dataset
    matched = webshop.match_catalog_requests(webshop.flatten_human_requests(instructions), pd.DataFrame(products))
    catalog, synthetic_tasks = webshop.prepare_webshop_pool(products, attributes)
    development, candidates = webshop.prepare_experiment_task_sets(
        synthetic_tasks, catalog, instructions, attributes, DEVELOPMENT_COUNT, synthetic_count,
        webshop.WEBSHOP_SEED, matched_human_count=len(matched),
    )
    return catalog, development[0], candidates


def _homework_task_sets(candidates, *, expanded):
    """Keep the original homework requests first when a custom split needs more."""
    human = candidates['Human-written']
    sampled_ids = {task['id'] for task in Random(webshop.WEBSHOP_SEED).sample(human, SAMPLE_HUMAN)}
    homework = {
        'Synthetic held-out': candidates['Synthetic held-out'][:SAMPLE_SYNTHETIC],
        'Human-written': [task for task in human if task['id'] in sampled_ids],
    }
    if not expanded:
        return homework
    selected_ids = {task['id'] for task in homework['Human-written']}
    return {
        'Synthetic held-out': candidates['Synthetic held-out'][:MAX_REQUESTS],
        'Human-written': homework['Human-written'] + [
            task for task in candidates['Human-written'] if task['id'] not in selected_ids
        ],
    }


def practice_checkout_table(request, catalog, *, results_limit, search_features=()):
    """Summarize one scripted checkout while using the simulator's actual scores."""
    # The shared practice script prints a transcript. This notebook displays a table instead.
    with redirect_stdout(StringIO()):
        store = webshop.run_practice_checkout(
            request, catalog, results_limit=results_limit, search_features=search_features,
        )

    product = store.products.get(store.current)
    receipt = store.history[-1]
    selections = ', '.join(f'{name}: {value}' for name, value in store.selected.items())
    details = {
        'Request': request['instruction'],
        'Search results': f'{len(store.results)} listings returned',
        'Purchased listing': f"{product['title']} ({store.current})" if store.done else 'No purchase',
        'Selected options': selections or 'None',
        'Task reward': f"{receipt['reward']:.2f}" if store.done else '—',
        'Exact target match': f"{receipt['exact_match']:.0f}" if store.done else '—',
    }
    return pd.DataFrame(details.items(), columns=['Field', 'Result'])


def run_manifest(task_sets, provider, config):
    """Describe exactly which data, tasks, settings, and code a run uses."""
    uses_python_rules = 'checkout_rules' in config
    sources = [SOURCE_DIR / 'helpers.py', SOURCE_DIR / 'webshopenv.py']
    methods = INTERACTIVE_METHODS
    if uses_python_rules:
        sources.extend((SOURCE_DIR / 'shopping_rules.py', SOURCE_DIR / 'webshop_results.py'))
        methods = ('ReAct + Python',) if config.get('checkpoint_scope') == 'react-checkout' else _ACT_RULE_METHODS
    return {
        'provider': provider,
        'config': config,
        'seed': webshop.WEBSHOP_SEED,
        'methods': list(methods),
        'task_ids': {name: [goal['id'] for goal in tasks] for name, tasks in task_sets.items()},
        'sha256': {
            path.name if path.parent == SOURCE_DIR else f'data/{path.name}':
                hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                *sources,
                *(MODULE_DIR / 'data' / name for name in webshop.WEBSHOP_FILES),
            )
        },
    }


def _compatible_manifest(recorded, current):
    """Accept checkpoints from earlier runners when the actual policy was unchanged."""
    if recorded == current:
        return True
    if current['config'].get('checkpoint_scope') == 'act-checkout':
        # ReAct + Python has its own scope. Match every field of the previous Act comparison.
        return recorded == {**current, 'sha256': {**current['sha256'], 'webshop_results.py': _PUBLISHED_ACT_RULES_RUNNER}}
    if current['methods'] != list(INTERACTIVE_METHODS):
        return False
    previous, updated = _BASELINE_HELPER_REVISION
    if current['sha256']['helpers.py'] != updated:
        return False
    return recorded == {**current, 'sha256': {**current['sha256'], 'helpers.py': previous}}


def _run_episode(goal, method, client, config, catalog):
    """Keep model failures separate from bugs and shopping-policy failures."""
    try:
        if method not in RULE_METHODS:
            return webshop.model_episode(goal, method, client, config, catalog), False
        env = CheckoutCheckedEnv(catalog, results_limit=config['results_limit'], search_features=config['search_features'])
        if method == 'Python':
            env.reset(goal)
            status = shop_with_rules(env, goal['instruction'], config['max_steps'])
            return webshop._episode_summary(env, method, goal, status, env.history, tokens=0), False
        baseline = method.split(' + ', 1)[0]
        episode = webshop.model_episode(goal, baseline, client, config, catalog, environment=env)
        return {**episode, 'method': method}, False
    except webshop.ModelRequestError as error:
        return {
            'id': goal['id'], 'instruction': goal['instruction'], 'method': method,
            'status': 'api_error', 'error': str(error), 'reward': None,
            'exact_match': None, 'trace': getattr(error, 'trace', []), 'target_id': goal['target_id'],
        }, error.stop_run


def _checkpoint_episodes(connection):
    """Read saved episodes in the same order used by the runner's exports."""
    return [json.loads(row) for (row,) in connection.execute('SELECT row FROM episodes ORDER BY ordering')]


def _export(connection, directory, manifest):
    """Publish compact traces and flat metrics from the durable checkpoint."""
    episodes = _checkpoint_episodes(connection)
    directory.mkdir(parents=True, exist_ok=True)
    traces = directory / 'episodes.jsonl.gz'
    staging = traces.with_suffix('.tmp')
    with gzip.open(staging, 'wt', encoding='utf-8') as stream:
        for episode in episodes:
            stream.write(json.dumps(episode, ensure_ascii=False) + '\n')
    staging.replace(traces)
    frame = pd.DataFrame(episodes)
    scores = directory / 'scores.csv'
    staging = scores.with_suffix('.tmp')
    frame.drop(columns=['trace'], errors='ignore').to_csv(staging, index=False)
    staging.replace(scores)
    public_manifest = {
        **manifest,
        'recorded': len(episodes),
        'api_errors': sum(episode['status'] == 'api_error' for episode in episodes),
        'planned': len(manifest['methods']) * sum(map(len, manifest['task_ids'].values())),
    }
    metadata = directory / 'manifest.json'
    staging = metadata.with_suffix('.tmp')
    staging.write_text(json.dumps(public_manifest, indent=2) + '\n', encoding='utf-8')
    staging.replace(metadata)
    _export_agent_transcripts(episodes, directory / 'traces')


def _export_agent_transcripts(episodes, folder):
    """Write one readable action log per agent alongside the structured episode export."""
    for method in (*INTERACTIVE_METHODS, *RULE_METHODS):
        rows = [row for row in episodes if row['method'] == method]
        if rows:
            folder.mkdir(parents=True, exist_ok=True)
            filename = method.lower().replace(' + ', '-with-')
            path = folder / f'{filename}.txt'
            staging = path.with_suffix('.tmp')
            contents = '\n\n'.join(episode_actions(row, details=True) for row in rows)
            staging.write_text(contents + '\n', encoding='utf-8')
            staging.replace(path)


def run_checkpointed(task_sets, catalog, *, checkpoint, output, config, client_factory,
                     selected_task_sets=None, methods=INTERACTIVE_METHODS, show_latest=True):
    """Run each missing episode, checkpoint immediately, and stop on hard model failures."""
    manifest = run_manifest(task_sets, 'local', config)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    local_display = LocalEvaluationDisplay(LOCAL_PROGRESS_INTERVAL) if len(methods) == 1 else None
    with closing(sqlite3.connect(checkpoint)) as connection, (local_display or nullcontext()):
        connection.execute('CREATE TABLE IF NOT EXISTS run (manifest TEXT NOT NULL)')
        connection.execute(
            'CREATE TABLE IF NOT EXISTS episodes (ordering INTEGER PRIMARY KEY, row TEXT NOT NULL)'
        )
        record = connection.execute('SELECT manifest FROM run').fetchone()
        if record is None:
            connection.execute('INSERT INTO run VALUES (?)', (json.dumps(manifest),))
            connection.commit()
        elif not _compatible_manifest(json.loads(record[0]), manifest):
            raise ValueError('The checkpoint belongs to different data, settings, or code.')

        existing = {ordering: json.loads(row) for ordering, row in connection.execute(
            'SELECT ordering, row FROM episodes'
        )}
        jobs = [
            (split, method, goal)
            for split, goals in task_sets.items() for goal in goals for method in manifest['methods']
        ]
        active_sets = task_sets if selected_task_sets is None else selected_task_sets
        active_ids = {split: {goal['id'] for goal in goals} for split, goals in active_sets.items()}
        if any(split not in task_sets or ids - {goal['id'] for goal in task_sets[split]}
               for split, ids in active_ids.items()):
            raise ValueError('Selected requests must belong to the checkpoint task sets.')
        selected = [(index, job) for index, job in enumerate(jobs)
                    if job[1] in methods and job[2]['id'] in active_ids.get(job[0], ())]
        # Count progress per agent and include scores already saved in the checkpoint.
        totals = Counter(method for _, (_, method, _) in selected)
        scored = Counter(
            method for index, (_, method, _) in selected
            if index in existing and existing[index]['status'] != 'api_error'
        )

        def report(method, message, *, show=False):
            """Publish progress from the same counters used by the checkpoint."""
            label = RULE_METHODS.get(method, AGENT_LABELS.get(method, method))
            count, total = scored[method], totals[method]
            if local_display is not None:
                local_display.status(label, count, total, message, show=show)
            else:
                print(f'{label} | {count}/{total} scored | {message}', flush=True)

        print(f'Local checkpoint at {checkpoint}', flush=True)
        for method in methods:
            remaining_count = totals[method] - scored[method]
            report(method, f'{remaining_count} remaining', show=True)
        if local_display is not None and show_latest:
            saved_rows = [existing[index] for index, _ in selected if index in existing]
            if saved_rows:
                latest = max(reversed(saved_rows), key=lambda row: row.get('recorded_at_ns', 0))
                local_display.latest(latest)

        remaining = [(index, job) for index, job in selected
                     if index not in existing or existing[index]['status'] == 'api_error']
        if not remaining:
            _export(connection, output, manifest)
            return

        model_episodes = sum(method != 'Python' for _, (_, method, _) in remaining)
        if model_episodes:
            call_budget = model_episodes * config['max_steps']
            print(f'Maximum model calls for remaining episodes: {call_budget} before retries.', flush=True)
            if local_display is not None:
                report(methods[0], 'Preparing the local model', show=True)
        try:
            # Run inference on the kernel thread so Interrupt can stop an active request.
            with (closing(client_factory()) if model_episodes else nullcontext()) as client:
                for offset, (index, (split, method, goal)) in enumerate(remaining):
                    report(method, f"Starting {goal['id']} ({split})")
                    episode, stop_run = _run_episode(goal, method, client, config, catalog)
                    episode.update(task_set=split, recorded_at_ns=time.time_ns())
                    connection.execute(
                        'INSERT OR REPLACE INTO episodes VALUES (?, ?)',
                        (index, json.dumps(episode, ensure_ascii=False)),
                    )
                    connection.commit()
                    if episode['status'] != 'api_error':
                        scored[method] += 1
                    note = episode.get('error', episode['status'])
                    report(method, f"{episode['id']} ({split}) | {note}")
                    if local_display is not None and show_latest:
                        local_display.latest(episode)
                    if offset % 10 == 0:
                        _export(connection, output, manifest)
                    if stop_run:
                        raise webshop.ModelRequestError('The local model could not continue. Rerun to resume.')
            if local_display is not None:
                report(methods[0], 'Evaluation finished', show=True)
        except KeyboardInterrupt:
            if local_display is not None:
                report(methods[0], 'Interrupted · completed episodes saved', show=True)
            print(f'Evaluation interrupted. Rerun to resume from {checkpoint}.', flush=True)
            raise
        finally:
            _export(connection, output, manifest)


def read_saved_episodes(path):
    """Read the structured export from a completed or interrupted run."""
    trace_file = path / 'episodes.jsonl.gz'
    if not trace_file.is_file():
        return pd.DataFrame()
    with gzip.open(trace_file, 'rt', encoding='utf-8') as stream:
        return pd.DataFrame(json.loads(line) for line in stream)


def saved_evaluation(task_sets, methods, config, *, checkpoint):
    """Read selected local scores from SQLite without starting the model."""
    if not checkpoint.is_file():
        return pd.DataFrame()
    with closing(sqlite3.connect(checkpoint.resolve().as_uri() + '?mode=ro', uri=True)) as connection:
        record = connection.execute('SELECT manifest FROM run').fetchone()
        manifest = json.loads(record[0]) if record else None
        episodes = pd.DataFrame(_checkpoint_episodes(connection))
    if manifest is None or episodes.empty:
        return episodes

    ids = {name: {task['id'] for task in tasks} for name, tasks in task_sets.items()}
    if (manifest['provider'] != 'local' or manifest['config'] != config
            or any(not values <= set(manifest['task_ids'].get(name, ())) for name, values in ids.items())):
        print('The saved outcomes use a different model configuration or request set.')
        return pd.DataFrame()

    in_scope = pd.Series(False, index=episodes.index)
    for name, task_ids in ids.items():
        in_scope |= episodes['task_set'].eq(name) & episodes['id'].isin(task_ids)
    return episodes.loc[in_scope & episodes['method'].isin(methods)].copy()


LLAMA_CPP_VERSION = 'v1.1.0'
# This binary release points to the same commit as v1.1.0.
LLAMA_CPP_CUDA_RELEASE = 'b12774'
LLAMA_CPP_CUDA_ASSETS = {
    'llama-b12774-bin-ubuntu-cuda-12.8-x64.tar.gz':
        '0b21de91989e04e7cca05a320b1c075046ce427b59256ba51038df61e52bd5fe',
    'cudart-llama-b12774-bin-ubuntu-cuda-12.8-x64.tar.gz':
        'b8fd3ce0bf1a3f437bcd2b2df81e635828d58f3c9f0606faddbe813d56589590',
}
STARTUP_PROGRESS_INTERVAL = LOCAL_PROGRESS_INTERVAL
LOCAL_SERVER_STARTUP_TIMEOUT = 15 * 60
LOCAL_SERVER_NO_LOG_TIMEOUT = 8 * 60


def local_model_config(model_url, context_size=8192):
    """Read the exact Hugging Face weights selected in the notebook."""
    url = urlsplit(model_url or '')
    parts = url.path.strip('/').split('/')
    if (url.scheme != 'https' or url.netloc != 'huggingface.co' or len(parts) != 5
            or not all(parts) or parts[2] != 'resolve' or Path(parts[-1]).suffix != '.gguf'):
        raise ValueError('Set LOCAL_MODEL_URL to a Hugging Face GGUF download URL with a revision.')
    owner, repository, _, revision, filename = parts
    return {
        **CONFIG, 'model': Path(filename).stem,
        'model_repository': f'{owner}/{repository}', 'model_revision': revision,
        'context_size': context_size, 'llama_cpp': LLAMA_CPP_VERSION, 'device': 'cuda',
        'enable_thinking': False,
    }


def _cuda_device():
    """Read the active GPU and its memory in MiB from this kernel."""
    is_wsl = 'microsoft' in platform.release().casefold()
    runtime = 'WSL kernel' if is_wsl else 'Python kernel'
    guidance = (
        f'{runtime}: {sys.executable} (working directory: {Path.cwd()}). '
        'In VS Code, use Select Kernel → Colab → New Colab Server, choose the L4, '
        'and select that server’s Python kernel. Then rerun setup.'
    )

    executable = which('nvidia-smi')
    # WSL exposes the Windows NVIDIA driver tools here even if PATH omits the directory.
    wsl_smi = Path('/usr/lib/wsl/lib/nvidia-smi')
    if executable is None and is_wsl and wsl_smi.is_file():
        executable = str(wsl_smi)
    if executable is None:
        raise RuntimeError(f'`nvidia-smi` is unavailable in this notebook kernel. {guidance}')

    try:
        devices = subprocess.check_output(
            [executable, '--query-gpu=name,compute_cap,memory.total,memory.free', '--format=csv,noheader,nounits'],
            text=True, stderr=subprocess.STDOUT,
        ).strip().splitlines()
    except subprocess.CalledProcessError as error:
        detail = (error.output or '').strip()
        raise RuntimeError(f'`nvidia-smi` could not query a GPU. {detail} {guidance}') from error
    except OSError as error:
        raise RuntimeError(f'Could not run {executable}: {error}. {guidance}') from error
    if not devices:
        raise RuntimeError(f'`nvidia-smi` found no GPUs in this notebook kernel. {guidance}')

    try:
        name, capability, total, free = (field.strip() for field in devices[0].split(','))
        return name, str(int(capability.replace('.', ''))), int(total), int(free)
    except ValueError as error:
        raise RuntimeError(f'Could not read GPU details from nvidia-smi: {devices[0]}') from error


def _cuda_architecture():
    """Report the GPU and architecture for older notebooks."""
    name, architecture, _, _ = _cuda_device()
    print(f'Local GPU: {name}', flush=True)
    return architecture


# Published file sizes are a pre-download lower-bound check. The server measures actual allocation.
_FINAL_WEIGHTS_GB = {'Qwen3.6-27B-Q8_0': 28.6, 'Qwen3.6-27B-Q5_K_M': 19.5}


def check_local_gpu(config):
    """Report available VRAM and reject a GPU that cannot hold the chosen weights."""
    name, architecture, total, free = _cuda_device()
    print(f'Local GPU: {name} | VRAM free: {free:,} of {total:,} MiB', flush=True)
    weight_gb = _FINAL_WEIGHTS_GB.get(config['model'])
    if weight_gb and free * 1024 ** 2 < weight_gb * 10 ** 9:
        raise RuntimeError(
            f'{config["model"]} needs about {weight_gb} GB for weights alone. '
            'Free GPU memory or select a GPU with more VRAM, then rerun the GPU check.'
        )
    return architecture


def _build_log_tail(path, lines):
    """Read the latest compiler messages for progress and errors."""
    return [line.strip() for line in path.read_text(encoding='utf-8', errors='replace').splitlines() if line.strip()][-lines:]


def _run_build_step(command, label, log_path):
    """Keep notebook output active even when the compiler is working silently."""
    print(f'{label} | Log at {log_path}', flush=True)
    started = time.monotonic()
    with log_path.open('w', encoding='utf-8') as output, subprocess.Popen(
        command, stdout=output, stderr=subprocess.STDOUT, start_new_session=True,
    ) as process:
        try:
            while True:
                try:
                    status = process.wait(timeout=STARTUP_PROGRESS_INTERVAL)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = int(time.monotonic() - started)
                    latest = _build_log_tail(log_path, 1)
                    detail = f' | {latest[0][:180]}' if latest else ''
                    print(f'{label} | Still running after {elapsed}s{detail}', flush=True)
        except KeyboardInterrupt:
            # Stop the compiler and any children, leaving completed build files available for a retry.
            for stop_signal in (signal.SIGTERM, signal.SIGKILL):
                try:
                    os.killpg(process.pid, stop_signal)
                except ProcessLookupError:
                    break
                try:
                    process.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    continue
            raise
    if status != 0:
        tail = '\n'.join(_build_log_tail(log_path, 12))
        raise RuntimeError(f'{label} failed with exit code {status}. See {log_path}.\n{tail}')
    print(f'{label} complete in {int(time.monotonic() - started)}s.', flush=True)


def _download_cuda_asset(name, checksum, destination):
    """Download and verify one official llama.cpp release archive."""
    url = f'https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_CUDA_RELEASE}/{name}'
    print(f'Downloading {name}', flush=True)
    digest = hashlib.sha256()
    downloaded = 0
    next_update = time.monotonic() + STARTUP_PROGRESS_INTERVAL
    with requests.get(url, stream=True, timeout=(15, 60)) as response, destination.open('wb') as archive:
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=1024 * 1024):
            archive.write(chunk)
            digest.update(chunk)
            downloaded += len(chunk)
            now = time.monotonic()
            if now >= next_update:
                print(f'{name} | {downloaded / 1e6:.0f} MB downloaded', flush=True)
                next_update = now + STARTUP_PROGRESS_INTERVAL
    if digest.hexdigest() != checksum:
        raise ValueError(f'Checksum mismatch for {name}.')


def _prebuilt_cuda_server(workspace):
    """Cache the official, checksum-verified assets and check that the server can see a CUDA device."""
    cache = workspace / f'llama-{LLAMA_CPP_CUDA_RELEASE}-cuda12'
    if not cache.is_dir():
        with TemporaryDirectory(prefix='llama-binary-', dir=workspace) as directory:
            staging = Path(directory)
            extracted = staging / 'extracted'
            for name, checksum in LLAMA_CPP_CUDA_ASSETS.items():
                archive = staging / name
                _download_cuda_asset(name, checksum, archive)
                kind = 'runtime' if name.startswith('cudart-') else 'server'
                destination = extracted / kind
                destination.mkdir(parents=True)
                with tarfile.open(archive) as bundle:
                    bundle.extractall(destination, filter='data')
                archive.unlink()
            extracted.rename(cache)

    binaries = list((cache / 'server').rglob('llama-server'))
    if len(binaries) != 1:
        raise RuntimeError('The CUDA archive did not contain one llama-server executable.')
    binary = binaries[0]
    library_dirs = sorted({str(path.parent) for path in cache.rglob('lib*.so*') if path.is_file()})
    env = os.environ.copy()
    env['LD_LIBRARY_PATH'] = os.pathsep.join(filter(None, [
        str(binary.parent), *library_dirs, env.get('LD_LIBRARY_PATH', ''),
    ]))
    probe = subprocess.run([str(binary), '--list-devices'], env=env, text=True, timeout=30,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if probe.returncode or not re.search(r'^\s*CUDA\d+:', probe.stdout, flags=re.MULTILINE):
        details = '\n'.join(probe.stdout.splitlines()[-5:])
        raise RuntimeError(f'The prebuilt server could not list a CUDA device.\n{details}')
    print(f'Using the prebuilt llama.cpp CUDA server ({LLAMA_CPP_CUDA_RELEASE}).', flush=True)
    return binary, env


def _cuda_server(workspace, architecture):
    """Reuse a CUDA server, with compilation as a fallback."""
    source = workspace / f'llama.cpp-{LLAMA_CPP_VERSION}'
    build = source / f'build-cuda-{architecture}'
    executable = build / 'bin' / 'llama-server'
    if executable.is_file():
        print(f'Using cached CUDA server at {executable}', flush=True)
        return executable, None
    if platform.system() == 'Linux' and platform.machine() == 'x86_64':
        try:
            return _prebuilt_cuda_server(workspace)
        except (OSError, RuntimeError, ValueError, requests.RequestException, tarfile.TarError,
                subprocess.SubprocessError) as error:
            print(f'Prebuilt CUDA server unavailable. Falling back to a source build.\n{error}', flush=True)

    install_missing_packages(cmake=True)
    if not source.is_dir():
        # Keep an interrupted clone from leaving an incomplete source checkout at the cache path.
        with TemporaryDirectory(prefix='llama-source-', dir=workspace) as directory:
            checkout = Path(directory) / 'source'
            _run_build_step(
                ['git', 'clone', '--depth', '1', '--branch', LLAMA_CPP_VERSION,
                 'https://github.com/ggml-org/llama.cpp.git', str(checkout)],
                'Fetching llama.cpp source', workspace / 'llama-clone.log',
            )
            checkout.rename(source)
    _run_build_step(
        ['cmake', '-S', str(source), '-B', str(build), '-DGGML_CUDA=ON',
         f'-DCMAKE_CUDA_ARCHITECTURES={architecture}', '-DLLAMA_CURL=OFF', '-DCMAKE_BUILD_TYPE=Release'],
        'Configuring the CUDA build', workspace / f'llama-configure-{architecture}.log',
    )
    _run_build_step(
        ['cmake', '--build', str(build), '--config', 'Release', '--target', 'llama-server',
         '--parallel', str(min(os.cpu_count() or 2, 2))],
        'Compiling llama.cpp with CUDA', workspace / f'llama-build-{architecture}.log',
    )
    return executable, None


def _wait_for_local_server(process, base_url, log):
    """Wait for Qwen to load, with a progress message and a specific failure reason."""
    started = time.monotonic()
    deadline = started + LOCAL_SERVER_STARTUP_TIMEOUT
    next_update = started + STARTUP_PROGRESS_INTERVAL
    last_log_update = started
    log_size = log.stat().st_size
    # The health endpoint is on loopback, so remote proxy settings must stay out of this check.
    with requests.Session() as session:
        session.trust_env = False
        while process.poll() is None:
            try:
                if session.get(f'{base_url}/health', timeout=2).status_code == 200:
                    print('Qwen is ready to score requests.', flush=True)
                    return
            except requests.RequestException:
                pass

            now = time.monotonic()
            # New log output extends the quiet period, up to the overall startup limit.
            current_size = log.stat().st_size
            if current_size != log_size:
                log_size = current_size
                last_log_update = now
            if now >= deadline or now - last_log_update >= LOCAL_SERVER_NO_LOG_TIMEOUT:
                break
            if now >= next_update:
                latest = _build_log_tail(log, 1)
                detail = f' | {latest[0][:180]}' if latest else ''
                print(f'Loading Qwen on the GPU | {int(now - started)}s elapsed{detail}', flush=True)
                next_update = now + STARTUP_PROGRESS_INTERVAL
            time.sleep(1)

    code = process.poll()
    if code is not None:
        reason = f'The llama.cpp server exited with code {code} while loading Qwen.'
    elif time.monotonic() >= deadline:
        reason = f'Qwen was still loading after {LOCAL_SERVER_STARTUP_TIMEOUT // 60} minutes.'
    else:
        reason = f'Qwen produced no new startup log output for {LOCAL_SERVER_NO_LOG_TIMEOUT // 60} minutes.'
    tail = '\n'.join(_build_log_tail(log, 40))
    raise RuntimeError(f'{reason} See {log}.\n{tail}')


class LocalWebShopModel:
    """Serve the pinned Qwen weights on the GPU assigned to the notebook."""

    def __init__(self, config, run_root=None):
        """Resolve storage for this model and its evaluation settings."""
        self.config = config.copy()
        identity = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
        root = run_root or os.getenv('WEBSHOP_CHECKPOINT_DIR')
        if root:
            self.run_dir = Path(root).expanduser().resolve() / identity
        else:
            self.run_dir = LOCAL_RESULTS_DIR / identity
        self.workspace = Path(gettempdir()) / 'webshop-llama'
        self.process = None
        self.base_url = None
        self.log_path = None

    @classmethod
    def for_evaluation(cls, task_sets, config):
        """Configure the fixed held-out run and reuse its existing checkpoint path."""
        return cls({
            **config,
            'held_out_requests': sum(map(len, task_sets.values())),
            'checkpoint_scope': 'course',
        })

    def start(self):
        """Load GGUF weights and wait for the loopback chat service to become ready."""
        if self.process is not None and self.process.poll() is None:
            return

        # Install inference dependencies only when there are episodes left to run.
        architecture = check_local_gpu(self.config)
        install_missing_packages('huggingface_hub', 'openai')
        from huggingface_hub import hf_hub_download

        self.workspace.mkdir(parents=True, exist_ok=True)
        executable, server_env = _cuda_server(self.workspace, architecture)
        repo_id = self.config['model_repository']
        filename = f"{self.config['model']}.gguf"
        print(f'Loading {repo_id}/{filename} from the Hugging Face cache or Hub.', flush=True)
        weights = hf_hub_download(repo_id, filename, revision=self.config['model_revision'], token=False)
        print('Starting Qwen on the GPU.', flush=True)
        with socket.socket() as listener:
            listener.bind(('127.0.0.1', 0))
            port = listener.getsockname()[1]
        self.base_url = f'http://127.0.0.1:{port}'
        log = self.workspace / f'llama-server-{port}.log'
        self.log_path = log
        command = [str(executable), '--model', weights, '--alias', self.config['model'],
                   '--host', '127.0.0.1', '--port', str(port), '--n-gpu-layers', 'all',
                   '--ctx-size', str(self.config['context_size']), '--parallel', '1',
                   '--jinja', '--reasoning', 'on' if self.config['enable_thinking'] else 'off',
                   '--no-context-shift']
        final_model = self.config['model'] in _FINAL_WEIGHTS_GB
        if final_model:
            # Keep full GPU offload and the requested context. The default warmup checks compute allocation.
            command += ['--fit', 'off']
        else:
            command.append('--no-warmup')
        with log.open('w', encoding='utf-8') as stream:
            self.process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=server_env)
        atexit.register(self.close)
        ready = False
        try:
            _wait_for_local_server(self.process, self.base_url, log)
            if final_model:
                _, _, total, free = _cuda_device()
                print(f'{self.config["model"]} ready with {self.config["context_size"]:,} context tokens. '
                      f'GPU memory free after startup and warmup: {free:,} of {total:,} MiB. '
                      f'Allocation details: {log}', flush=True)
            ready = True
        finally:
            if not ready:
                self.close()

    def client(self):
        """Provide a local chat client that can restart a server that exited mid-run."""
        self.start()
        from openai import APIConnectionError, OpenAI

        def connect():
            return OpenAI(base_url=f'{self.base_url}/v1', api_key='local', timeout=180, max_retries=0)

        client = connect()
        restarted = False

        def create(**kwargs):
            """Reconnect once if the server died. The shared retry logic resends the request."""
            nonlocal client, restarted
            try:
                return client.chat.completions.create(**kwargs)
            except APIConnectionError:
                code = self.process.poll() if self.process is not None else None
                if not restarted and code is not None:
                    restarted = True
                    print(f'Local server exited with code {code}. Restarting once. Log at {self.log_path}', flush=True)
                    client.close()
                    self.close()
                    self.start()
                    client = connect()
                raise

        return SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
            close=lambda: client.close(),
        )

    def close(self):
        """Stop the inference server and release memory when the notebook finishes."""
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process = None
            atexit.unregister(self.close)


def _illustrate_agent_prompt(method, request, full_prompt):
    """Show a short input excerpt and an example of the requested reply format."""
    first_message = full_prompt.split('\n\nFIRST USER MESSAGE\n', 1)[1]
    rule = webshop.agent_prompt_instructions(method)
    query_words = webshop.query_from_instruction(request['instruction']).split()[:6]
    action = f"Action: search[{' '.join(query_words)}]"
    return f'{rule}\n\n{first_message}', action


def evaluation_config(config, *, max_steps=None, results_limit=None, search_features=(), capture_prompts=False):
    """Version the scorer and keep each controlled treatment in its own checkpoint."""
    settings = {
        **config, 'reward_policy': REWARD_POLICY, 'navigation_policy': webshop.GUIDED_NAVIGATION_POLICY,
        'prompt_policy': webshop.INTERACTIVE_PROMPT_VERSION,
        'search_features': [name for name in SEARCH_FEATURES if name in search_features],
        'capture_prompts': capture_prompts, 'trace_version': 2,
    }
    if set(search_features).difference(SEARCH_FEATURES):
        raise ValueError(f'Unknown search feature in {search_features!r}.')
    if max_steps is not None:
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError('MAX_STEPS must be a positive integer.')
        settings['max_steps'] = max_steps
    if results_limit is not None:
        if type(results_limit) is not int or results_limit < 1:
            raise ValueError('RESULTS_LIMIT must be a positive integer.')
        settings['results_limit'] = results_limit
    return settings


class WebShopExperiment:
    """Prepare and run the local notebook experiment."""

    def __init__(self, total_requests=20, human_requests=5, *, model, max_steps=None,
                 results_limit=None, search_features=(), capture_prompts=False, client_factory=None,
                 dataset=None):
        """Select the requests and configure the local model."""
        original_config = local_model_config(model)
        config = evaluation_config(original_config, max_steps=max_steps, results_limit=results_limit,
                                   search_features=search_features, capture_prompts=capture_prompts)
        if type(total_requests) is not int or not 1 <= total_requests <= MAX_REQUESTS:
            raise ValueError(f'TOTAL_REQUESTS must be an integer from 1 to {MAX_REQUESTS}.')
        if type(human_requests) is not int or human_requests < 0:
            raise ValueError('HUMAN_REQUESTS must be a nonnegative integer.')
        if human_requests > MAX_HUMAN or human_requests > total_requests:
            raise ValueError(f'HUMAN_REQUESTS cannot exceed {MAX_HUMAN} or TOTAL_REQUESTS.')

        synthetic_requests = total_requests - human_requests
        expanded = synthetic_requests > SAMPLE_SYNTHETIC or human_requests > SAMPLE_HUMAN

        pool_size = MAX_REQUESTS if expanded else SAMPLE_SYNTHETIC
        self.catalog, self.practice_request, candidates = _load_request_pool(pool_size, dataset)
        homework = _homework_task_sets(candidates, expanded=expanded)
        requested_counts = {'Synthetic held-out': synthetic_requests, 'Human-written': human_requests}
        self.evaluation_sets = {
            name: tasks[:requested_counts[name]] for name, tasks in homework.items() if requested_counts[name]
        }

        config['task_split'] = requested_counts
        self.local_model = LocalWebShopModel.for_evaluation(self.evaluation_sets, config)
        self.client_factory = client_factory or self.local_model.client
        self.checkpoint = self.local_model.run_dir / 'checkpoint.sqlite3'
        self.episodes = {}
        self.previous_results = ()

    def reuse_checkpoints(self, previous_results):
        """Load compatible scores so the next treatment can run by itself."""
        self.previous_results = tuple(previous_results)
        config = self.local_model.config
        self.checkpoint = self._find_checkpoint(self.checkpoint, config)
        for methods, path, settings in (
            (INTERACTIVE_METHODS, self.checkpoint, config),
            (_ACT_RULE_METHODS, *self._rule_checkpoint('Act + Python')),
            (('ReAct + Python',), *self._rule_checkpoint('ReAct + Python')),
        ):
            rows = saved_evaluation(self.evaluation_sets, methods, settings, checkpoint=path)
            if not rows.empty:
                for method, episodes in rows.groupby('method', sort=False):
                    self.episodes[method] = episodes.copy()

    def _find_checkpoint(self, checkpoint, config):
        """Prefer the current checkpoint, then an exact match from a prior checkout."""
        if checkpoint.exists() or os.getenv('WEBSHOP_CHECKPOINT_DIR'):
            return checkpoint
        expected = None
        for root in self.previous_results:
            path = root / checkpoint.parent.name / checkpoint.name
            if not path.is_file():
                continue
            expected = expected or run_manifest(self.evaluation_sets, 'local', config)
            with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)) as connection:
                record = connection.execute('SELECT manifest FROM run').fetchone()
            if record and _compatible_manifest(json.loads(record[0]), expected):
                return path
        return checkpoint

    def _rule_checkpoint(self, method):
        """Keep ReAct + Python separate from the completed Python and Act-only treatments."""
        scope = 'react-checkout' if method == 'ReAct + Python' else 'act-checkout'
        config = {**self.local_model.config, 'checkout_rules': CHECKOUT_RULES_VERSION, 'checkpoint_scope': scope}
        return self._find_checkpoint(LocalWebShopModel(config).run_dir / 'checkpoint.sqlite3', config), config

    def show_requests(self):
        """Preview one synthetic and one human-written request without answer fields."""
        tasks = pd.concat([pd.DataFrame(rows) for rows in self.evaluation_sets.values()], ignore_index=True)
        preview = tasks.groupby('source', sort=False).head(1)[['source', 'id', 'instruction']]
        webshop.display_light_table(preview.rename(columns={
            'source': 'Source', 'id': 'Request ID', 'instruction': 'Shopping request',
        }))

    def show_practice_checkout(self):
        """Show the purchase and score for one scripted request."""
        table = practice_checkout_table(
            self.practice_request, self.catalog, results_limit=self.local_model.config['results_limit'],
            search_features=self.local_model.config['search_features'],
        )
        webshop.display_light_table(table)

    def show_prompt(self, method, *, illustrative=True):
        """Display the first-turn input and an illustrative reply side by side."""
        prompt = webshop.format_agent_prompt(method, self.practice_request, self.catalog, self.local_model.config)
        excerpt, reply = _illustrate_agent_prompt(method, self.practice_request, prompt)
        panels = [('Prompt excerpt', excerpt)]
        if illustrative:
            panels.append(('Illustrative reply (written example)', reply))
        display_agent_example(panels, full_prompt=prompt)

    def evaluate(self, method):
        """Run or resume one agent and display its results."""
        if method not in INTERACTIVE_METHODS:
            raise ValueError(f'{method!r} is outside this comparison.')
        config = self.local_model.config
        print(f'Model: {config["model"]}', flush=True)
        try:
            run_checkpointed(
                self.evaluation_sets, self.catalog, checkpoint=self.checkpoint,
                output=self.checkpoint.parent, config=config, client_factory=self.client_factory,
                methods=(method,), show_latest=False,
            )
        except KeyboardInterrupt:
            self.close()
            raise
        episodes = saved_evaluation(self.evaluation_sets, (method,), config, checkpoint=self.checkpoint)
        self.episodes[method] = episodes
        print(f'Action transcripts and structured episodes saved under {self.checkpoint.parent}', flush=True)

    def evaluate_with_rules(self, method):
        """Run the Python shopper or an interactive agent with the Python checkout check."""
        if method not in RULE_METHODS:
            raise ValueError(f'{method!r} does not use the Python checkout rules.')
        checkpoint, config = self._rule_checkpoint(method)
        directory = checkpoint.parent
        try:
            run_checkpointed(
                self.evaluation_sets, self.catalog, checkpoint=checkpoint,
                output=directory, config=config, client_factory=self.client_factory,
                methods=(method,), show_latest=False,
            )
        except KeyboardInterrupt:
            self.close()
            raise
        self.episodes[method] = saved_evaluation(self.evaluation_sets, (method,), config, checkpoint=checkpoint)
        print(f'Scores and action traces saved under {directory}', flush=True)
        _display_results(self.episodes, self.evaluation_sets, {method: RULE_METHODS[method]})

    def show_all_results(self):
        """Display all methods and compare agents with and without the same check."""
        table = _display_results(self.episodes, self.evaluation_sets, {**AGENT_LABELS, **RULE_METHODS})
        rows = table.set_index('Agent')
        for method, label in AGENT_LABELS.items():
            before, after = rows.loc[label], rows.loc[RULE_METHODS[f'{method} + Python']]
            if any(row['Scored'] != row['Planned'] for row in (before, after)):
                print(f'{label} comparison pending until both rows are fully scored.')
                continue
            full = (after['Full-reward success rate'] - before['Full-reward success rate']) * 100
            reward = after['Average reward'] - before['Average reward']
            cost = after['Average model tokens'] - before['Average model tokens']
            print(f'Adding the Python check to {label} changed full-reward success by {full:+.1f} percentage points, '
                  f'average reward by {reward:+.3f}, and average token use by {cost:+,.0f}. '
                  f'The check blocked {int(after["Checkout blocks"])} checkout attempts.')

    def show_agent_example(self, method, *, unsuccessful=False):
        """Display one real transcript from the current run, with the recorded checkout."""
        episodes = self.episodes.get(method, pd.DataFrame())
        rows = [row for row in episodes.to_dict('records')
                if row['status'] != 'api_error' and any(
                    step.get('model_output') or step.get('model_choice') for step in row.get('trace', ())
                )]
        if unsuccessful:
            if rows and all(row['reward'] < 1.0 for row in rows):
                # The representative episode already showed a failure.
                return
            rows = [row for row in rows if row['reward'] < 1.0]
        if not rows:
            print('No unsuccessful model trace is available.' if unsuccessful else 'No scored model trace is available.')
            return

        # Prefer a checkout with a reasoning step when one is available.
        row = max(rows, key=lambda row: (
            row['reward'] == 1.0, bool(row.get('purchased_id')),
            any(step.get('thought') for step in row['trace']),
        ))
        heading = 'Recorded model episode'
        if row['reward'] == 1.0:
            heading = 'Recorded full-reward episode'
        elif unsuccessful:
            heading = 'Recorded attempt below full reward'
        trace = episode_actions(row, details=True, include_raw=False, observation_limit=360)
        if purchased := row.get('purchased_id'):
            title = next((product['title'] for product in self.catalog if product['id'] == purchased), purchased)
            options = ', '.join(f'{key}: {value}' for key, value in row['selection'].items()) or 'none'
            trace += f'\n\nPurchase: {title}\nSelected options: {options}'
        else:
            trace += '\n\nNo purchase was completed.'
        display_agent_example([(heading, trace)], scroll=True)

    def show_comparison(self):
        """Show the selected agents and chart only a complete comparison."""
        table = _teaching_metrics(self.episodes, sum(map(len, self.evaluation_sets.values())))
        display_table = table.round(3)
        for column in ('Full-reward success rate', 'Purchase completion rate'):
            display_table[column] = table[column].map('{:.1%}'.format, na_action='ignore')
        print(f'Model: {self.local_model.config["model"]}', flush=True)
        webshop.display_light_table(display_table.astype(object).where(display_table.notna(), '—'))
        if not table['Scored'].eq(table['Planned']).all():
            print('The comparison is incomplete. Rerun the agent cells to resume.')
            return

        import matplotlib.pyplot as plt

        with plt.style.context('default'):
            axis = table.set_index('Agent')[['Average reward', 'Full-reward success rate', 'Purchase completion rate']].plot.bar(
                rot=0, color=['#346989', '#288176', '#b08442'], ylim=(0, 1), figsize=(8, 3.5),
            )
            axis.set_xlabel('')
            axis.set_ylabel('Reward or share of tasks')
            axis.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13), fontsize=9)
            axis.get_figure().tight_layout()
            plt.show()
        _explain_teaching_metrics(table)

    def close(self):
        """Release a local model started by this experiment."""
        self.local_model.close()


def _teaching_metrics(episodes_by_method, planned, *, labels=None):
    """Summarize the selected agents' scored episodes and coverage."""
    rows = []
    for method, label in (AGENT_LABELS if labels is None else labels).items():
        episodes = episodes_by_method.get(method, pd.DataFrame())
        scored = episodes.loc[episodes['reward'].notna() & episodes['status'].ne('api_error')] if not episodes.empty else episodes
        row = {'Agent': label, 'Planned': planned, 'Scored': len(scored)}
        if not scored.empty:
            full_reward = scored['reward'].eq(1.0)
            row.update({
                'Average reward': scored['reward'].mean(),
                'Tasks with full reward': f'{full_reward.sum()} / {len(scored)}',
                'Full-reward success rate': full_reward.mean(),
                'Purchase completion rate': scored['purchased_id'].notna().mean(),
                'Average actions': scored['steps'].mean(),
                'Average model tokens': scored['tokens'].mean(),
                'Average inference time (s)': scored['latency_s'].mean() if 'latency_s' in scored else None,
            })
        rows.append(row)
    columns = ['Agent', 'Planned', 'Scored', 'Average reward', 'Tasks with full reward',
               'Full-reward success rate', 'Purchase completion rate', 'Average actions',
               'Average model tokens', 'Average inference time (s)']
    return pd.DataFrame(rows, columns=columns)


def _display_results(episodes, task_sets, labels):
    """Render the light-theme results and show how often the new check intervened."""
    table = _teaching_metrics(episodes, sum(map(len, task_sets.values())), labels=labels)
    table['Checkout blocks'] = [
        sum(step.get('checkout_blocked', False) for trace in episodes[method]['trace'] for step in trace)
        if method in RULE_METHODS and method in episodes and not episodes[method].empty else None
        for method in labels
    ]
    _show_results_table(table)
    return table


def _show_results_table(table):
    """Format the shared metrics for a light-theme notebook table."""
    display = table.round(3)
    for column in ('Full-reward success rate', 'Purchase completion rate'):
        display[column] = table[column].map('{:.1%}'.format, na_action='ignore')
    if display['Checkout blocks'].notna().any():
        display['Checkout blocks'] = display['Checkout blocks'].astype('Int64')
    webshop.display_light_table(display.astype(object).where(display.notna(), '—'))


def _explain_teaching_metrics(table):
    """Summarize measured differences using only the matched, scored requests."""
    rows = table.set_index('Agent')
    act, react = rows.loc['Act-only'], rows.loc['ReAct']
    reward_gap = react['Average reward'] - act['Average reward']
    success_gap = react['Full-reward success rate'] - act['Full-reward success rate']
    direction = 'higher' if reward_gap > 0 else 'lower' if reward_gap < 0 else 'the same'
    print(f'ReAct earned {direction} average reward compared with Act-only ({reward_gap:+.3f}). '
          f'Full-reward success changed by {100 * success_gap:+.1f} percentage points.')
    for column, unit in (('Average model tokens', 'tokens'), ('Average inference time (s)', 'seconds')):
        if pd.notna(react[column]) and pd.notna(act[column]):
            print(f'Average difference per request: {react[column] - act[column]:+,.1f} {unit}.')


# Notebook displays


def episode_actions(episode, *, details=False, include_raw=True, observation_limit=None):
    """Format the store actions and model decisions from one saved episode."""
    label = 'Act-only' if episode['method'] == 'Act' else episode['method']
    status = episode.get('error') or episode['status']
    reward = episode.get('reward')
    score = f' | reward {reward:.3f}' if reward is not None else ''
    lines = [f"{label} · {episode['id']} · {status}{score}", episode.get('instruction', '')]
    for step in episode.get('trace') or []:
        action = step.get('action') or 'No valid action parsed'
        outcome = ' (rejected)' if not step.get('valid', True) else ''
        if step.get('thought'):
            lines.append(f"   Thought: {step['thought']}")
        lines.append(f"{step['step']}. {action}{outcome}")
        if step.get('model_choice'):
            lines.append(f"   Model choice: {step['model_choice']}")
        if details and (include_raw or not step.get('action')) and step.get('model_output'):
            lines.append(f"   Raw model reply: {step['model_output']}")
        if details and (observation := step.get('observation')):
            if observation_limit is not None and len(observation) > observation_limit:
                observation = observation[:observation_limit].rstrip() + '…'
            lines.append(f"   Observation: {observation}")
    if not episode.get('trace'):
        lines.append('No actions were recorded for this attempt.')
    return '\n'.join(lines)


def display_agent_example(panels, *, full_prompt=None, scroll=False):
    """Render a readable transcript using the notebook's light colors and escaped text."""
    from IPython.display import display

    # Preserve line breaks in prompt and reply text while keeping the cards readable on narrow screens.
    card_style = (
        'flex:1 1 260px;min-width:0;border:1px solid #c7d3e1;'
        'border-radius:8px;background-color:#ffffff;color:#182536;overflow:hidden'
    )
    label_style = 'padding:8px 12px;background-color:#e0f3f2;color:#135d60;font-weight:700'
    text_style = (
        'margin:0;padding:10px 12px;background-color:#f5f8fc;color:#182536;'
        'white-space:pre-wrap;overflow-wrap:anywhere'
    )
    if scroll:
        text_style += ';max-height:360px;overflow:auto'
    cards = [
        f'<div style="{card_style}"><div style="{label_style}">{escape(label)}</div>'
        f'<pre style="{text_style}">{escape(text)}</pre></div>'
        for label, text in panels
    ]
    html = '<div style="display:flex;flex-wrap:wrap;gap:12px">' + ''.join(cards) + '</div>'
    plain = '\n\n'.join(f'{label}\n{text}' for label, text in panels)
    if full_prompt is not None:
        html += (
            '<details style="margin-top:8px"><summary>Full prompt</summary>'
            f'<pre style="{text_style}">{escape(full_prompt)}</pre></details>'
        )
        plain += f'\n\nFull prompt\n{full_prompt}'
    display({'text/html': html, 'text/plain': plain}, raw=True)


def _notebook_renderer():
    """Return the Jupyter renderer when executing inside a notebook kernel."""
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display
    except ImportError:
        return None
    if getattr(get_ipython(), 'kernel', None) is None:
        return None

    def render(body, handle):
        panel = HTML('<div style="background:#f5f8fc;color:#182536;border:1px solid #c7d3e1;'
                     'border-radius:8px;padding:10px 12px;max-width:700px">' + body + '</div>')
        if handle is None:
            return display(panel, display_id=True)
        handle.update(panel)
        return handle

    return render


class LocalEvaluationDisplay:
    """Refresh one progress panel on a timer and replace the latest episode panel as it finishes."""

    def __init__(self, interval):
        self.interval = interval
        self.render = _notebook_renderer()
        self.progress_handle = self.trace_handle = None
        self.started = time.monotonic()
        self.stopped = Event()
        self.lock = Lock()
        self.state = None
        self.thread = None

    def __enter__(self):
        # Carry the cell's display context into the background heartbeat.
        context = copy_context()
        self.thread = Thread(target=context.run, args=(self._heartbeat,), daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.thread.join()

    def status(self, label, scored, total, message, *, show=False):
        """Remember the current status and optionally display it immediately."""
        with self.lock:
            self.state = label, scored, total, message
            if show:
                self._show_progress()

    def _heartbeat(self):
        """Publish progress during long model calls without moving inference off the kernel thread."""
        while not self.stopped.wait(self.interval):
            with self.lock:
                if self.state is not None:
                    self._show_progress()

    def _show_progress(self):
        label, scored, total, message = self.state
        status = f'{message} · {int(time.monotonic() - self.started)}s elapsed'
        if self.render is None:
            print(f'{label} | {scored}/{total} scored | {status}', flush=True)
            return
        body = (f'<strong>{escape(label)} · {scored}/{total} scored</strong><br>'
                f'<progress style="width:100%;accent-color:#197477" value="{scored}" max="{max(total, 1)}" '
                f'aria-label="{escape(label)} evaluation progress"></progress>'
                f'<div>{escape(status)}</div>')
        self.progress_handle = self.render(body, self.progress_handle)

    def latest(self, episode):
        """Replace the displayed transcript after the episode has been committed."""
        text = episode_actions(episode)
        if self.render is None:
            print(text, flush=True)
            return
        body = ('<strong>Latest recorded episode</strong>'
                '<pre style="white-space:pre-wrap;max-height:260px;overflow:auto;margin-bottom:0">'
                f'{escape(text)}</pre>')
        self.trace_handle = self.render(body, self.trace_handle)
