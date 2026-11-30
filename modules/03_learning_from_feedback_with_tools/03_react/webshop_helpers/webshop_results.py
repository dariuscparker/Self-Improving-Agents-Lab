"""Run, checkpoint, and load the WebShop experiment results."""
from collections import Counter
from contextlib import closing, nullcontext, redirect_stdout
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
from textwrap import shorten
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import pandas as pd
import requests

from . import helpers as webshop
from .webshop_display import LocalEvaluationDisplay, episode_actions
from .webshopenv import SEARCH_FEATURES

SOURCE_DIR = Path(__file__).resolve().parent
MODULE_DIR = SOURCE_DIR.parent
LOCAL_RESULTS_DIR = MODULE_DIR / 'results' / 'local'
LEGACY_LOCAL_RESULTS_DIR = MODULE_DIR / 'react_webshop_results' / 'local'
METHODS = ('Act', 'Reason-only', 'ReAct')
AGENT_LABELS = {'Reason-only': 'Reason-only', 'Act': 'Act-only', 'ReAct': 'ReAct'}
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
    return {
        'provider': provider,
        'config': config,
        'seed': webshop.WEBSHOP_SEED,
        'methods': list(METHODS),
        'task_ids': {name: [goal['id'] for goal in tasks] for name, tasks in task_sets.items()},
        'sha256': {
            path.name if path.parent == SOURCE_DIR else f'data/{path.name}':
                hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                SOURCE_DIR / 'helpers.py', SOURCE_DIR / 'webshopenv.py',
                *(MODULE_DIR / 'data' / name for name in webshop.WEBSHOP_FILES),
            )
        },
    }


def _run_episode(goal, method, client, config, catalog):
    """Keep model failures separate from bugs and shopping-policy failures."""
    try:
        return webshop.model_episode(goal, method, client, config, catalog), False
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
    for method in METHODS:
        rows = [row for row in episodes if row['method'] == method]
        if rows:
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f'{method.lower()}.txt'
            staging = path.with_suffix('.tmp')
            contents = '\n\n'.join(episode_actions(row, details=True) for row in rows)
            staging.write_text(contents + '\n', encoding='utf-8')
            staging.replace(path)


def run_checkpointed(task_sets, catalog, *, checkpoint, output, config, client_factory,
                     selected_task_sets=None, methods=METHODS):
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
        elif json.loads(record[0]) != manifest:
            raise ValueError('The checkpoint belongs to different data, settings, or code.')

        existing = {ordering: json.loads(row) for ordering, row in connection.execute(
            'SELECT ordering, row FROM episodes'
        )}
        jobs = [
            (split, method, goal)
            for split, goals in task_sets.items() for goal in goals for method in METHODS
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
            label = 'Act-only' if method == 'Act' else method
            count, total = scored[method], totals[method]
            if local_display is not None:
                local_display.status(label, count, total, message, show=show)
            else:
                print(f'{label} | {count}/{total} scored | {message}', flush=True)

        print(f'Local checkpoint at {checkpoint}', flush=True)
        for method in methods:
            remaining_count = totals[method] - scored[method]
            report(method, f'{remaining_count} remaining', show=True)
        if local_display is not None:
            saved_rows = [existing[index] for index, _ in selected if index in existing]
            if saved_rows:
                latest = max(reversed(saved_rows), key=lambda row: row.get('recorded_at_ns', 0))
                local_display.latest(latest)

        remaining = [(index, job) for index, job in selected
                     if index not in existing or existing[index]['status'] == 'api_error']
        if not remaining:
            _export(connection, output, manifest)
            return

        call_budget = sum(1 if method == 'Reason-only' else config['max_steps']
                          for _, (_, method, _) in remaining)
        print(f'Maximum model calls for remaining episodes: {call_budget} before retries.', flush=True)
        if local_display is not None:
            report(methods[0], 'Preparing the local model', show=True)
        try:
            # Run inference on the kernel thread so Interrupt can stop an active request.
            with closing(client_factory()) as client:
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
                    if local_display is not None:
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


def _cuda_architecture():
    """Report the GPU visible to this kernel and return its CUDA architecture."""
    is_wsl = 'microsoft' in platform.release().casefold()
    runtime = 'WSL kernel' if is_wsl else 'Python kernel'
    guidance = (
        f'{runtime}: {sys.executable} (working directory: {Path.cwd()}). '
        'In VS Code, use Select Kernel → Colab → New Colab Server, choose an NVIDIA GPU such as the L4, '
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
            [executable, '--query-gpu=name,compute_cap', '--format=csv,noheader'],
            text=True, stderr=subprocess.STDOUT,
        ).strip().splitlines()
    except subprocess.CalledProcessError as error:
        detail = (error.output or '').strip()
        raise RuntimeError(f'`nvidia-smi` could not query a GPU. {detail} {guidance}') from error
    except OSError as error:
        raise RuntimeError(f'Could not run {executable}: {error}. {guidance}') from error
    if not devices:
        raise RuntimeError(f'`nvidia-smi` found no GPUs in this notebook kernel. {guidance}')

    name, _, capability = devices[0].rpartition(',')
    architecture = capability.strip().replace('.', '')
    if not architecture.isdigit():
        raise RuntimeError(f'Could not read the GPU compute capability from nvidia-smi: {devices[0]}')
    print(f'Local GPU: {name.strip()}', flush=True)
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

    from .webshop_setup import install_missing_packages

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
            # An existing run keeps its checkpoint path so it can resume in place.
            legacy = LEGACY_LOCAL_RESULTS_DIR / identity
            if not (self.run_dir / 'checkpoint.sqlite3').is_file() and (legacy / 'checkpoint.sqlite3').is_file():
                self.run_dir = legacy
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
            'checkpoint_scope': 'held-out',
        })

    def start(self):
        """Load GGUF weights and wait for the loopback chat service to become ready."""
        if self.process is not None and self.process.poll() is None:
            return

        # Install inference dependencies only when there are episodes left to run.
        from .webshop_setup import install_missing_packages

        architecture = _cuda_architecture()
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
                   # Start serving as soon as weights are loaded. The first request initializes GPU kernels.
                   '--jinja', '--reasoning', 'on' if self.config['enable_thinking'] else 'off',
                   '--no-warmup', '--no-context-shift']
        with log.open('w', encoding='utf-8') as stream:
            self.process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, env=server_env)
        atexit.register(self.close)
        ready = False
        try:
            _wait_for_local_server(self.process, self.base_url, log)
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


def _display_agent_example(panels, *, full_prompt=None, scroll=False):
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


def _illustrate_agent_prompt(method, request, full_prompt):
    """Show a short input excerpt and an example of the requested reply format."""
    first_message = full_prompt.split('\n\nFIRST USER MESSAGE\n', 1)[1]
    rule = webshop.agent_prompt_instructions(method)
    if method == 'Reason-only':
        # Use a listing the model actually sees. Offer only options visible on that listing.
        if not first_message.startswith('{'):
            return f'{rule}\n\n{first_message}', 'No reply for this request.'
        first_listing = json.loads(first_message)['candidates'][0]
        options = {
            name: value for name, value in request['required_options'].items()
            if value in first_listing['options'].get(name, ())
        }
        title = shorten(first_listing['title'], width=105, placeholder='…')
        excerpt = (
            f"{rule}\n\nRequest: {request['instruction']}\n\n"
            f"One candidate shown: {title}\n"
            f"ASIN: {first_listing['asin']} | Listed price: {first_listing['price']}"
        )
        if options:
            excerpt += '\nOptions shown here: ' + ', '.join(f'{name}: {value}' for name, value in options.items())
        return excerpt, json.dumps({'asin': first_listing['asin'], 'options': options}, ensure_ascii=False)
    query_words = webshop.query_from_instruction(request['instruction']).split()[:6]
    action = f"Action: search[{' '.join(query_words)}]"
    if method == 'ReAct':
        action = f'Thought: I’ll look for a matching listing, then check its options.\n{action}'
    return f'{rule}\n\n{first_message}', action


def _navigation_counts(trace):
    """Count searches and opened listings, including traces saved before navigation flags."""
    queries, result_sets, opened = set(), set(), set()
    searches = repeats = 0
    for step in trace:
        action = step.get('action') or ''
        observation = step.get('observation') or ''
        if step.get('valid') and action.startswith('search['):
            searches += 1
            if 'repeated_search' in step:
                repeats += bool(step['repeated_search'])
            else:
                words = frozenset(re.findall(r'[a-z0-9]+', action[7:-1].casefold()))
                results = frozenset(re.findall(r'^\[([A-Za-z0-9]+)\] ', observation, re.MULTILINE))
                complete = bool(results) or observation.startswith('No matching products')
                repeats += words in queries or (complete and results in result_sets)
                queries.add(words)
                if complete:
                    result_sets.add(results)
        elif step.get('valid') and action.startswith('click['):
            if 'opened_listing' in step:
                listing = step['opened_listing']
            else:
                # A legacy listing click names the same ID as the item page it opens.
                match = re.match(r'^Item \[([^\]]+)\]', observation)
                listing = match[1] if match and match[1].casefold() == action[6:-1].casefold() else None
            if listing:
                opened.add(listing)
    return searches, repeats, len(opened)


def evaluation_config(config, *, max_steps=None, results_limit=None, search_features=(), capture_prompts=False):
    """Version the scorer and keep each controlled treatment in its own checkpoint."""
    settings = {
        **config, 'reward_policy': REWARD_POLICY, 'navigation_policy': webshop.GUIDED_NAVIGATION_POLICY,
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

    def __init__(self, total_requests=25, human_requests=5, *, model, max_steps=None,
                 results_limit=None, search_features=(), capture_prompts=False, client_factory=None, dataset=None):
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

        self.checkpoint_tasks = homework
        self.historical_runs = [
            LocalWebShopModel.for_evaluation(homework, legacy_config)
            for legacy_config in (
                {**original_config, 'navigation_policy': webshop.GUIDED_NAVIGATION_POLICY},
                original_config,
            )
        ]
        self.local_model = LocalWebShopModel.for_evaluation(homework, config)
        self.client_factory = client_factory or self.local_model.client
        self.checkpoint = self.local_model.run_dir / 'checkpoint.sqlite3'
        self.episodes = {}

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
            panels.append(('Illustrative reply', reply))
        _display_agent_example(panels, full_prompt=prompt)

    def evaluate(self, method, *, show_summary=True):
        """Run or resume one agent and display its results."""
        config = self.local_model.config
        print(f'Model: {config["model"]}', flush=True)
        try:
            run_checkpointed(
                self.checkpoint_tasks, self.catalog, checkpoint=self.checkpoint,
                output=self.local_model.run_dir, config=config, client_factory=self.client_factory,
                selected_task_sets=self.evaluation_sets, methods=(method,),
            )
        except KeyboardInterrupt:
            self.close()
            raise
        episodes = saved_evaluation(self.evaluation_sets, (method,), config, checkpoint=self.checkpoint)
        self.episodes[method] = episodes
        if show_summary:
            _display_agent_completion_results(episodes, self.evaluation_sets)
        print(f'Action transcripts and structured episodes saved under {self.local_model.run_dir}', flush=True)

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
        heading = 'Recorded unsuccessful attempt' if unsuccessful else 'Recorded model episode'
        trace = episode_actions(row, details=True, include_raw=False)
        if purchased := row.get('purchased_id'):
            title = next((product['title'] for product in self.catalog if product['id'] == purchased), purchased)
            options = ', '.join(f'{key}: {value}' for key, value in row['selection'].items()) or 'none'
            trace += f'\n\nPurchase: {title}\nSelected options: {options}'
        else:
            trace += '\n\nNo purchase was completed.'
        _display_agent_example([(heading, trace)], scroll=True)

    def show_comparison(self):
        """Show the teaching metrics and chart only a complete comparison."""
        table = _teaching_metrics(self.episodes, sum(map(len, self.evaluation_sets.values())))
        display_table = table.round(3)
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

    def explain_comparison(self):
        """Interpret the same requests after all three agents have scored them."""
        table = _teaching_metrics(self.episodes, sum(map(len, self.evaluation_sets.values()))).set_index('Agent')
        if not table['Scored'].eq(table['Planned']).all():
            print('Complete all three evaluations to interpret the comparison.')
            return

        react = table.loc['ReAct']
        for label in ('Reason-only', 'Act-only'):
            baseline = table.loc[label]
            reward_gap = react['Average reward'] - baseline['Average reward']
            success_gap = react['Full-reward success rate'] - baseline['Full-reward success rate']
            print(f'ReAct compared with {label} on these requests. Mean reward difference {reward_gap:+.3f}. '
                  f'Full-reward success difference {100 * success_gap:+.1f} percentage points.')
        print('Read the traces alongside these scores to see whether reasoning helped the agent use store feedback.')

    def show_results(self):
        """Compare all three agents in the notebook's presentation order."""
        agents = {'Reason-only': 'Reason-only', 'Act-only': 'Act', 'ReAct': 'ReAct'}
        episodes = {label: self.episodes.get(method, pd.DataFrame()) for label, method in agents.items()}
        display_completion_results(episodes, self.evaluation_sets)

    def show_navigation_diagnostics(self, *, original=False):
        """Display navigation from the active run or replay the original local checkpoint."""
        episodes_by_method = self.episodes
        if original:
            for run in self.historical_runs:
                checkpoint = run.run_dir / 'checkpoint.sqlite3'
                episodes = saved_evaluation(
                    self.evaluation_sets, ('Act', 'ReAct'), run.config, checkpoint=checkpoint,
                )
                if not episodes.empty:
                    print(f'Historical diagnostics · legacy scorer with known false positives ({checkpoint}).')
                    break
            else:
                print('No original Act-only or ReAct episodes are available in this runtime.')
                return
            episodes_by_method = dict(tuple(episodes.groupby('method')))

        rows = []
        first_react_limit = None
        for method, label in (('Act', 'Act-only'), ('ReAct', 'ReAct')):
            for episode in episodes_by_method.get(method, pd.DataFrame()).to_dict('records'):
                if episode['status'] == 'api_error':
                    rows.append({'Agent': label, 'Request': episode['id'], 'Status': episode.get('error', 'API error')})
                    continue
                trace = episode.get('trace') or []
                searches, repeats, opened = _navigation_counts(trace)
                rows.append({
                    'Agent': label,
                    'Request': episode['id'],
                    'Status': episode['status'],
                    'Turns': episode['steps'],
                    'Searches': searches,
                    'Repeated searches': repeats,
                    'Listings opened': opened,
                    'Invalid actions': episode.get('invalid_actions'),
                    'Turns with a thought': sum(bool(step.get('thought')) for step in trace),
                })
                if method == 'ReAct' and episode['status'] == 'step_limit' and first_react_limit is None:
                    first_react_limit = episode
        if rows:
            webshop.display_light_table(pd.DataFrame(rows))
        if first_react_limit is not None:
            print('ReAct trace for a request that reached the turn limit')
            print(webshop.format_trace(first_react_limit, max_obs_chars=200))

    def explain_results(self):
        """Show the paired comparison and a recorded failure."""
        frames = [self.episodes[method] for method in ('Act', 'ReAct', 'Reason-only') if method in self.episodes]
        explain_results(frames, self.evaluation_sets)

    def close(self):
        """Release a local model started by this experiment."""
        self.local_model.close()


def _teaching_metrics(episodes_by_method, planned):
    """Summarize the five teaching metrics over scored episodes, with coverage."""
    rows = []
    for method, label in AGENT_LABELS.items():
        episodes = episodes_by_method.get(method, pd.DataFrame())
        scored = episodes.loc[episodes['reward'].notna() & episodes['status'].ne('api_error')] if not episodes.empty else episodes
        row = {'Agent': label, 'Planned': planned, 'Scored': len(scored)}
        if not scored.empty:
            row.update({
                'Average reward': scored['reward'].mean(),
                'Full-reward success rate': scored['reward'].eq(1.0).mean(),
                'Purchase completion rate': scored['purchased_id'].notna().mean(),
                'Average actions': scored['steps'].mean(),
                'Average model tokens': scored['tokens'].mean(),
            })
        rows.append(row)
    columns = ['Agent', 'Planned', 'Scored', 'Average reward', 'Full-reward success rate',
               'Purchase completion rate', 'Average actions', 'Average model tokens']
    return pd.DataFrame(rows, columns=columns)


def _completion_metrics(episodes, planned):
    """Count full rewards and report the two averages over scored attempts."""
    rewards = pd.Series(dtype=float)
    if not episodes.empty:
        rewards = episodes.loc[episodes['status'].ne('api_error'), 'reward'].dropna()
    incomplete = rewards.loc[rewards.lt(1.0)]
    return {
        'Tasks with full reward': f'{rewards.eq(1.0).sum()} / {planned}',
        'Average reward on incomplete tasks': f'{incomplete.mean():.3f}' if not incomplete.empty else '—',
        'Average reward on all scored tasks': f'{rewards.mean():.3f}' if not rewards.empty else '—',
        'Unscored': planned - len(rewards),
    }


def _display_agent_completion_results(episodes, task_sets):
    """Show one agent's results by request type and overall."""
    rows = []
    for name, tasks in task_sets.items():
        subset = episodes if episodes.empty else episodes.loc[episodes['task_set'].eq(name)]
        rows.append({'Request type': name, **_completion_metrics(subset, len(tasks))})
    rows.append({'Request type': 'Overall', **_completion_metrics(episodes, sum(map(len, task_sets.values())))})
    table = pd.DataFrame(rows)
    if table['Unscored'].eq(0).all():
        table = table.drop(columns='Unscored')
    webshop.display_light_table(table)


def display_completion_results(agent_episodes, task_sets):
    """Display the same overall metrics with one column per agent."""
    planned = sum(map(len, task_sets.values()))
    table = pd.DataFrame({
        agent: _completion_metrics(episodes, planned) for agent, episodes in agent_episodes.items()
    })
    if table.loc['Unscored'].eq(0).all():
        table = table.drop(index='Unscored')
    table = table.rename_axis('Metric').reset_index()
    webshop.display_light_table(table)
    return table


def explain_results(episode_frames, task_sets):
    """Describe matched evidence and show a representative recorded shopping failure."""
    frames = [frame for frame in episode_frames if frame is not None and not frame.empty]
    episodes = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    planned = len(METHODS) * sum(map(len, task_sets.values()))
    scored = episodes.loc[episodes['status'].ne('api_error')] if not episodes.empty else episodes
    print(f'Held-out outcomes scored: {len(scored)}/{planned}.')
    if len(scored) < planned:
        print('Partial evaluation. The saved outcomes do not establish overall performance.')
    if scored.empty:
        print('No scored held-out outcomes are available to compare.')
        return
    for split in task_sets:
        rows = scored.loc[scored['task_set'].eq(split)]
        act = rows.loc[rows['method'].eq('Act')]
        react = rows.loc[rows['method'].eq('ReAct')]
        paired = set(act['id']) & set(react['id'])
        if not paired:
            print(f'{split} — no paired Act-only and ReAct scores yet.')
            continue
        act = act.loc[act['id'].isin(paired)]
        react = react.loc[react['id'].isin(paired)]
        print(
            f'{split} — {len(paired)} paired requests. ReAct minus Act-only: '
            f'mean reward {react["reward"].mean() - act["reward"].mean():+.3f}, '
            f'full reward {react["reward"].eq(1).mean() - act["reward"].eq(1).mean():+.1%}, '
            f'exact match {react["exact_match"].mean() - act["exact_match"].mean():+.1%}, '
            f'average latency {react["latency_s"].mean() - act["latency_s"].mean():+.2f} s.'
        )
        tokens = act['tokens'].notna().all() and react['tokens'].notna().all()
        if tokens:
            print(f'  Average reported tokens: ReAct {react["tokens"].mean():,.0f}, Act-only {act["tokens"].mean():,.0f}.')
    failures = scored.loc[scored['reward'].lt(1.0)]
    if not failures.empty:
        failure = failures.iloc[0].to_dict()
        print(f'\nExample failure ({failure["task_set"]}, {failure["status"]})\n'
              + webshop.format_trace(failure, max_obs_chars=150))
