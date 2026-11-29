"""Run, checkpoint, and load the WebShop experiment results."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import closing, nullcontext, redirect_stdout
import argparse
import atexit
from email.utils import parsedate_to_datetime
import gzip
import hashlib
from html import escape
from io import StringIO
import json
import math
import os
from pathlib import Path
import platform
from random import Random
import re
import signal
import socket
import sqlite3
import subprocess
import tarfile
from tempfile import TemporaryDirectory, gettempdir
from textwrap import shorten
from threading import Lock
import time
from types import SimpleNamespace
from urllib.parse import urlsplit

import pandas as pd
import requests

import helpers as webshop

MODULE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = MODULE_DIR / 'results' / 'gemini'
CHECKPOINT = MODULE_DIR / 'react_webshop_results' / 'gemini.sqlite3'
METHODS = ('Act', 'Reason-only', 'ReAct')
DEMO_SET = 'Development example'
PROVIDER = 'gemini'
PROVIDER_MODELS = {
    'gemini': 'gemini-3.5-flash-lite',
    'groq': 'openai/gpt-oss-120b',
    'openai': 'gpt-5.4-mini',
}
REQUEST_INTERVAL = 6.1
RATE_LIMIT_COOLDOWN = 60
DEVELOPMENT_COUNT = 20
EXPERIMENT_SIZES = {'debug': (3, 2), 'sample': (20, 5), 'extended': (40, 10), 'full': (200, 13)}
DEFAULT_EXPERIMENT_MODE = 'sample'
CONFIG = {
    'model': PROVIDER_MODELS[PROVIDER], 'max_steps': 12, 'results_limit': 5,
    'temperature': 0, 'max_output_tokens': 350, 'observation_chars': 1800,
}


class ProviderQuotaExhausted(RuntimeError):
    """The configured Gemini provider could not continue after rate-limit handling."""


def model_config(provider, model=None):
    """Return the experiment settings with a model and output budget for the provider."""
    config = {**CONFIG, 'model': model or PROVIDER_MODELS[provider]}
    if config['model'].startswith('openai/gpt-oss-') and provider == 'groq':
        config['max_output_tokens'] = 1024
    return config


def select_experiment_tasks(full_sets, mode, *, seed=webshop.WEBSHOP_SEED):
    """Select nested held-out subsets while preserving the full checkpoint's ordering."""
    synthetic_count, human_count = EXPERIMENT_SIZES[mode]
    synthetic = full_sets['Synthetic held-out']
    human = full_sets['Human-written']
    selected_ids = {task['id'] for task in Random(seed).sample(human, human_count)}
    return {
        'Synthetic held-out': synthetic[:synthetic_count],
        'Human-written': [task for task in human if task['id'] in selected_ids],
    }


def _load_request_pool(synthetic_count):
    """Load the shared catalog, one practice request, and the held-out request pool."""
    products, attributes, instructions, matched = webshop.load_webshop_experiment_data()
    catalog, synthetic_tasks = webshop.prepare_webshop_pool(products, attributes)
    development, candidates = webshop.prepare_experiment_task_sets(
        synthetic_tasks, catalog, instructions, attributes, DEVELOPMENT_COUNT, synthetic_count,
        webshop.WEBSHOP_SEED, matched_human_count=len(matched),
    )
    return catalog, development[0], candidates


def _homework_task_sets(candidates, *, expanded):
    """Keep the original homework requests first when a custom split needs more."""
    homework = select_experiment_tasks(candidates, 'sample')
    if not expanded:
        return homework
    selected_ids = {task['id'] for task in homework['Human-written']}
    return {
        'Synthetic held-out': candidates['Synthetic held-out'][:sum(EXPERIMENT_SIZES['sample'])],
        'Human-written': homework['Human-written'] + [
            task for task in candidates['Human-written'] if task['id'] not in selected_ids
        ],
    }


def practice_checkout_table(request, catalog, *, results_limit):
    """Summarize one scripted checkout while using the simulator's actual scores."""
    # The shared practice script prints a transcript. This notebook displays a table instead.
    with redirect_stdout(StringIO()):
        store = webshop.run_practice_checkout(request, catalog, results_limit=results_limit)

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
            name: hashlib.sha256((MODULE_DIR / name).read_bytes()).hexdigest()
            for name in ['helpers.py', 'webshopenv.py']
            + [f'data/{name}' for name in webshop.WEBSHOP_FILES]
        },
    }


def _run_episode(goal, method, client, config, catalog):
    """Keep provider failures separate from bugs and shopping-policy failures."""
    try:
        return webshop.model_episode(goal, method, client, config, catalog), False
    except webshop.HostedModelError as error:
        return {
            'id': goal['id'], 'instruction': goal['instruction'], 'method': method,
            'status': 'api_error', 'error': str(error), 'reward': None,
            'exact_match': None, 'trace': [], 'target_id': goal['target_id'],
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
    if {'Synthetic held-out', 'Human-written'} <= manifest['task_ids'].keys():
        full_sets = {name: [{'id': identifier} for identifier in ids]
                     for name, ids in manifest['task_ids'].items()}
        public_manifest['held_out_coverage'] = {}
        available = (len(full_sets['Synthetic held-out']), len(full_sets['Human-written']))
        for mode, (synthetic_count, human_count) in EXPERIMENT_SIZES.items():
            if synthetic_count > available[0] or human_count > available[1]:
                continue
            # Local runs checkpoint the selected requests, rather than a superset of modes.
            if manifest['provider'] == 'local' and (synthetic_count, human_count) != available:
                continue
            selected = select_experiment_tasks(full_sets, mode, seed=manifest['seed'])
            keys = {(name, task['id']) for name, tasks in selected.items() for task in tasks}
            rows = [row for row in episodes if (row['task_set'], row['id']) in keys]
            public_manifest['held_out_coverage'][mode] = {
                'planned': len(manifest['methods']) * len(keys),
                'recorded': len(rows),
                'scored': sum(row['status'] != 'api_error' for row in rows),
            }
    metadata = directory / 'manifest.json'
    staging = metadata.with_suffix('.tmp')
    staging.write_text(json.dumps(public_manifest, indent=2) + '\n', encoding='utf-8')
    staging.replace(metadata)


def paced_client(client, minimum_interval=REQUEST_INTERVAL, *, provider=None):
    """Space request starts and pause every worker when the provider rate-limits a request."""
    from openai import APIStatusError

    lock = Lock()
    next_request = 0.0

    def create(**kwargs):
        """Reserve the next request start, then call the provider outside the lock."""
        nonlocal next_request
        while True:
            with lock:
                now = time.monotonic()
                delay = next_request - now
                if delay <= 0:
                    next_request = now + minimum_interval
                    break
            time.sleep(delay)
        try:
            if provider in ('groq', 'openai') and 'max_tokens' in kwargs:
                kwargs['max_completion_tokens'] = kwargs.pop('max_tokens')
            if provider == 'groq' and kwargs.get('model', '').startswith('openai/gpt-oss-'):
                kwargs['reasoning_effort'] = 'low'
            response = client.chat.completions.create(**kwargs)
        except APIStatusError as error:
            if error.status_code == 429:
                retry_after = error.response.headers.get('retry-after')
                cooldown = _rate_limit_delay(retry_after)
                with lock:
                    next_request = max(next_request, time.monotonic() + cooldown)
                print(f'Provider rate limit (HTTP 429). Pausing new requests for {cooldown:.0f} seconds.', flush=True)
            raise
        return response

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
        close=client.close,
    )


def _hosted_client(provider, minimum_interval=REQUEST_INTERVAL):
    """Load hosted inference dependencies only when an API request is needed."""
    from webshop_setup import install_missing_packages

    install_missing_packages('openai')
    return paced_client(webshop.build_client(provider), minimum_interval, provider=provider)


def _rate_limit_delay(retry_after):
    """Use the provider's delay in seconds or as an HTTP date, with a fallback when absent."""
    if retry_after:
        try:
            delay = float(retry_after)
        except ValueError:
            try:
                delay = parsedate_to_datetime(retry_after).timestamp() - time.time()
            except (ValueError, OverflowError):
                return RATE_LIMIT_COOLDOWN
        if math.isfinite(delay):
            return max(1, delay)
    return RATE_LIMIT_COOLDOWN


def _notebook_progress():
    """Return a live progress display in a notebook and use console logs elsewhere."""
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display
    except ImportError:
        return None

    if getattr(get_ipython(), 'kernel', None) is None:
        return None

    handle = None

    def update(label, scored, total, status):
        """Update a single light-theme bar for the current agent."""
        nonlocal handle
        result = HTML(
            '<div style="background:#f5f8fc;color:#182536;border:1px solid #c7d3e1;'
            'border-radius:8px;padding:10px 12px;max-width:560px">'
            f'<strong>{escape(label)} · {scored}/{total} scored</strong><br>'
            f'<progress style="width:100%;accent-color:#197477" value="{scored}" max="{max(total, 1)}" '
            f'aria-label="{escape(label)} evaluation progress"></progress>'
            f'<div>{escape(status)}</div></div>'
        )
        if handle is None:
            handle = display(result, display_id=True)
        else:
            handle.update(result)

    return update


def _evaluate_batch(batch, pool, client, config, catalog, report):
    """Run one batch and yield completed episodes as they become available."""
    pending = {}
    for index, (split, method, goal) in batch:
        report(method, f"Starting {goal['id']} ({split})")
        args = (goal, method, client, config, catalog)
        if pool is None:
            episode, stop_run = _run_episode(*args)
            yield index, split, episode, stop_run
        else:
            pending[pool.submit(_run_episode, *args)] = (index, split)
    for future in as_completed(pending):
        index, split = pending[future]
        episode, stop_run = future.result()
        yield index, split, episode, stop_run


def run_checkpointed(task_sets, catalog, *, checkpoint, output, workers,
                     minimum_interval=REQUEST_INTERVAL, provider=PROVIDER, config=CONFIG,
                     selected_task_sets=None, methods=METHODS, client_factory=None):
    """Run each missing episode, checkpoint immediately, and stop on hard provider failures."""
    manifest = run_manifest(task_sets, provider, config)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(checkpoint)) as connection:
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

        notebook_progress = _notebook_progress() if len(methods) == 1 else None

        def report(method, message):
            """Publish progress from the same counters used by the checkpoint."""
            label = 'Act-only' if method == 'Act' else method
            count, total = scored[method], totals[method]
            print(f'{label} | {count}/{total} scored | {message}', flush=True)
            if notebook_progress is not None:
                notebook_progress(label, count, total, message)

        if provider == 'local':
            print(f'Local checkpoint at {checkpoint}', flush=True)
        for method in methods:
            remaining_count = totals[method] - scored[method]
            report(method, f'{remaining_count} remaining ({provider})')

        remaining = [(index, job) for index, job in selected
                     if index not in existing or existing[index]['status'] == 'api_error']
        if not remaining:
            _export(connection, output, manifest)
            return

        if notebook_progress is not None and provider == 'local':
            report(methods[0], 'Preparing the local model')
        if client_factory is None:
            client = _hosted_client(provider, minimum_interval)
        else:
            client = client_factory()
        try:
            # A one-worker notebook run stays on the kernel thread so Interrupt can stop an active call.
            executor = ThreadPoolExecutor(max_workers=workers) if workers > 1 else nullcontext()
            with executor as pool:
                rate_limited_batches = 0
                for offset in range(0, len(remaining), workers):
                    batch = remaining[offset:offset + workers]
                    hard_failure = False
                    quota_exhausted = False
                    rate_limited = 0
                    for index, split, episode, stop_run in _evaluate_batch(batch, pool, client, config, catalog, report):
                        episode['task_set'] = split
                        connection.execute(
                            'INSERT OR REPLACE INTO episodes VALUES (?, ?)',
                            (index, json.dumps(episode, ensure_ascii=False)),
                        )
                        connection.commit()
                        existing[index] = episode
                        hard_failure |= stop_run
                        note = episode.get('error', episode['status'])
                        if episode['status'] != 'api_error':
                            scored[episode['method']] += 1
                        rate_limited += note.startswith('HTTP 429')
                        quota_exhausted |= stop_run and note.startswith('HTTP 429')
                        report(episode['method'], f"{episode['id']} ({split}) | {note}")
                    rate_limited_batches = rate_limited_batches + 1 if rate_limited == len(batch) else 0
                    if offset == 0 or offset % (workers * 10) == 0:
                        _export(connection, output, manifest)
                    if quota_exhausted or rate_limited_batches >= 2:
                        raise ProviderQuotaExhausted(f'{provider} quota prevented more episodes.')
                    if hard_failure:
                        raise webshop.HostedModelError('Stopped on a provider error. Resume when access is restored.')
        except KeyboardInterrupt:
            print(f'Evaluation interrupted. Rerun to resume from {checkpoint}.', flush=True)
            raise
        finally:
            client.close()
            _export(connection, output, manifest)


def read_saved_episodes(path=RESULTS_DIR):
    """Read saved demo and evaluation episodes without contacting the model provider."""
    trace_file = path / 'episodes.jsonl.gz'
    if not trace_file.is_file():
        return pd.DataFrame()
    with gzip.open(trace_file, 'rt', encoding='utf-8') as stream:
        return pd.DataFrame(json.loads(line) for line in stream)


def export_checkpoint(checkpoint=CHECKPOINT, output=RESULTS_DIR):
    """Refresh the saved artifacts from a checkpoint without making model calls."""
    with closing(sqlite3.connect(checkpoint.resolve().as_uri() + '?mode=ro', uri=True)) as connection:
        (manifest,) = connection.execute('SELECT manifest FROM run').fetchone()
        _export(connection, output, json.loads(manifest))


def provider_paths(provider, config=None):
    """Keep each provider's checkpoints and result artifacts in separate paths."""
    run_name = provider
    if config is not None and config != model_config(provider):
        settings = json.dumps(config, sort_keys=True).encode()
        run_name += '-' + hashlib.sha256(settings).hexdigest()[:12]
    return CHECKPOINT.with_name(f'{run_name}.sqlite3'), RESULTS_DIR.with_name(run_name)


def saved_evaluation(
    task_sets, methods, provider, config, *, path=RESULTS_DIR, checkpoint=None, show_traces=False, show_summary=True,
):
    """Display saved outcomes from a checkpoint or its exported files."""
    if checkpoint is not None and checkpoint.is_file():
        with closing(sqlite3.connect(checkpoint.resolve().as_uri() + '?mode=ro', uri=True)) as connection:
            record = connection.execute('SELECT manifest FROM run').fetchone()
            manifest = json.loads(record[0]) if record else None
            episodes = pd.DataFrame(_checkpoint_episodes(connection))
    else:
        metadata = path / 'manifest.json'
        manifest = json.loads(metadata.read_text(encoding='utf-8')) if metadata.is_file() else None
        episodes = read_saved_episodes(path)

    if manifest is None or episodes.empty:
        print('No saved outcomes are available for this run.')
        return episodes, None
    ids = {name: {task['id'] for task in tasks} for name, tasks in task_sets.items()}
    if (manifest['provider'] != provider or manifest['config'] != config
            or any(not values <= set(manifest['task_ids'].get(name, ())) for name, values in ids.items())):
        print('The saved outcomes use a different model configuration or request set.')
        return pd.DataFrame(), None

    in_scope = pd.Series(False, index=episodes.index)
    for name, task_ids in ids.items():
        in_scope |= episodes['task_set'].eq(name) & episodes['id'].isin(task_ids)
    episodes = episodes.loc[in_scope & episodes['method'].isin(methods)].copy()
    coverage = pd.DataFrame(
        {'task_set': split, 'method': method, 'planned': len(tasks)}
        for split, tasks in task_sets.items() for method in methods
    )
    attempts = episodes.assign(api_error=episodes['status'].eq('api_error'))
    attempted = attempts.groupby(['task_set', 'method'], as_index=False).agg(
        episodes=('id', 'size'), api_errors=('api_error', 'sum'),
    )
    coverage = coverage.merge(attempted, on=['task_set', 'method'], how='left')
    for column in ('episodes', 'api_errors'):
        coverage[column] = coverage[column].fillna(0).astype(int)
    coverage['unattempted'] = coverage['planned'] - coverage['episodes']
    coverage['n'] = coverage['episodes'] - coverage['api_errors']
    scored = attempts.loc[~attempts['api_error']]
    metrics = ['exact_match_rate', 'full_reward_success_rate', 'avg_webshop_reward',
               'avg_steps', 'avg_invalid_actions', 'avg_tokens', 'avg_latency_s']
    if not scored.empty:
        scores = pd.concat(
            [webshop.summarize(group).assign(task_set=name)
             for name, group in scored.groupby('task_set')], ignore_index=True,
        )
        coverage = coverage.merge(scores.drop(columns='n'), on=['task_set', 'method'], how='left')
    coverage = coverage.reindex(columns=[*coverage.columns.difference(metrics, sort=False), *metrics])
    if show_summary:
        view = coverage.assign(method=coverage['method'].replace({
            'Act': 'Act-only', 'Reason-only': 'Reason-only (one-shot selection)',
        }))
        webshop.display_light_table(view.round(3))
    if show_traces:
        for row in episodes.to_dict('records'):
            print(webshop.format_trace(row, max_obs_chars=220), end='\n\n')
    return episodes.assign(provider=provider, model=config['model']), coverage.assign(
        provider=provider, model=config['model'],
    )


class EvaluationSession:
    """Run one model with shared checkpoint, quota, and result handling."""

    def __init__(self, provider, config, *, paths=None, client_factory=None, saved_only=False):
        self.provider = provider
        self.config = config.copy()
        self.paths = paths or provider_paths(provider, config)
        self.client_factory = client_factory
        self.saved_only = saved_only
        self.quota_exhausted = False

    def _evaluate(self, task_sets, catalog, methods):
        """Run an entire cell with a single provider and model."""
        if not self.config['model'].strip():
            raise ValueError('Set MODEL_NAME in the experiment settings cell.')
        if self.client_factory is None:
            client = _hosted_client(self.provider)
        else:
            client = self.client_factory()
        with closing(client):
            return webshop.run_webshop_comparison(task_sets, catalog, methods, client, self.config)

    def evaluate(self, task_sets, catalog, methods, *, show_traces=False, checkpoint_tasks=None, show_summary=True):
        """Show live outcomes or resume the selected slice of a checkpointed run."""
        print(f'Provider: {self.provider} | Model: {self.config["model"]}', flush=True)
        checkpoint, output = self.paths
        if self.saved_only:
            return saved_evaluation(task_sets, methods, self.provider, self.config, path=output,
                                    checkpoint=checkpoint, show_traces=show_traces, show_summary=show_summary)

        if checkpoint_tasks is not None:
            if not self.quota_exhausted:
                try:
                    run_checkpointed(checkpoint_tasks, catalog, checkpoint=checkpoint, output=output,
                                     workers=1, provider=self.provider, config=self.config,
                                     selected_task_sets=task_sets, methods=methods,
                                     client_factory=self.client_factory)
                except ProviderQuotaExhausted as error:
                    self.quota_exhausted = True
                    print(f'{error} The checkpoint is saved for a later resume.', flush=True)
            return saved_evaluation(task_sets, methods, self.provider, self.config,
                                    path=output, show_traces=show_traces, show_summary=show_summary)

        episodes, summary = self._evaluate(task_sets, catalog, methods)
        episodes = episodes.assign(provider=self.provider, model=self.config['model'])
        summary = summary.assign(provider=self.provider, model=self.config['model'])
        if show_summary:
            webshop.display_light_table(summary.round(3))
        if show_traces:
            for row in episodes.to_dict('records'):
                print(webshop.format_trace(row, max_obs_chars=220), end='\n\n')
        return episodes, summary


# Keep the original notebook interface available to existing callers.
LiveProvider = EvaluationSession


def show_evaluation(task_sets, catalog, methods, provider, config, *, live,
                    show_traces=False, live_provider=None, checkpoint_tasks=None):
    """Use saved results by default and make live calls only on request."""
    if live:
        session = live_provider or EvaluationSession(provider, config)
        return session.evaluate(task_sets, catalog, methods, show_traces=show_traces,
                                checkpoint_tasks=checkpoint_tasks)
    _, path = provider_paths(provider, config)
    return saved_evaluation(task_sets, methods, provider, config, path=path, show_traces=show_traces)


# Local GPU inference

LLAMA_CPP_VERSION = 'v1.1.0'
# This binary release points to the same commit as v1.1.0.
LLAMA_CPP_CUDA_RELEASE = 'b12774'
LLAMA_CPP_CUDA_ASSETS = {
    'llama-b12774-bin-ubuntu-cuda-12.8-x64.tar.gz':
        '0b21de91989e04e7cca05a320b1c075046ce427b59256ba51038df61e52bd5fe',
    'cudart-llama-b12774-bin-ubuntu-cuda-12.8-x64.tar.gz':
        'b8fd3ce0bf1a3f437bcd2b2df81e635828d58f3c9f0606faddbe813d56589590',
}
STARTUP_PROGRESS_INTERVAL = 30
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
    """Detect the compute capability of the GPU assigned to the runtime."""
    message = 'Select a Colab GPU runtime before running the local Qwen evaluation. A T4 is the target.'
    try:
        devices = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=name,compute_cap', '--format=csv,noheader'],
            text=True, stderr=subprocess.DEVNULL,
        ).splitlines()
    except (OSError, subprocess.CalledProcessError) as error:
        raise RuntimeError(message) from error
    if not devices:
        raise RuntimeError(message)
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

    from webshop_setup import install_missing_packages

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
        """Keep the local results separate from every hosted checkpoint."""
        self.config = config.copy()
        identity = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:12]
        root = Path(run_root or os.getenv('WEBSHOP_CHECKPOINT_DIR') or CHECKPOINT.parent / 'local')
        self.run_dir = root.expanduser().resolve() / identity
        self.workspace = Path(gettempdir()) / 'webshop-llama'
        self.process = None
        self.base_url = None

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
        from webshop_setup import install_missing_packages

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
        """Connect to loopback using the same chat interface as the experiment runner."""
        self.start()
        from openai import OpenAI

        return OpenAI(base_url=f'{self.base_url}/v1', api_key='local', timeout=180, max_retries=0)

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


def _display_agent_example(panels, *, full_prompt=None):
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


class WebShopExperiment:
    """Share the same notebook workflow across local and hosted model providers."""

    def __init__(self, total_requests=25, human_requests=5, *, provider='local', model=None, saved_only=False):
        """Select the requests and connect the shared runner to one model provider."""
        if provider != 'local' and provider not in PROVIDER_MODELS:
            raise ValueError(f"Choose MODEL_PROVIDER from: local, {', '.join(PROVIDER_MODELS)}.")
        config = local_model_config(model) if provider == 'local' else model_config(provider, model)
        standard_synthetic, standard_human = EXPERIMENT_SIZES['sample']
        max_total = standard_synthetic + standard_human
        max_human = EXPERIMENT_SIZES['full'][1]
        if type(total_requests) is not int or not 1 <= total_requests <= max_total:
            raise ValueError(f'TOTAL_REQUESTS must be an integer from 1 to {max_total}.')
        if type(human_requests) is not int or human_requests < 0:
            raise ValueError('HUMAN_REQUESTS must be a nonnegative integer.')
        if human_requests > max_human or human_requests > total_requests:
            raise ValueError(f'HUMAN_REQUESTS cannot exceed {max_human} or TOTAL_REQUESTS.')

        synthetic_requests = total_requests - human_requests
        expanded = synthetic_requests > standard_synthetic or human_requests > standard_human

        # Hosted runs keep the original full checkpoint so the saved Gemini results can be reused.
        if provider != 'local':
            pool_size = EXPERIMENT_SIZES['full'][0]
        else:
            pool_size = max_total if expanded else standard_synthetic
        self.catalog, self.practice_request, candidates = _load_request_pool(pool_size)
        homework = _homework_task_sets(candidates, expanded=expanded)
        requested_counts = {'Synthetic held-out': synthetic_requests, 'Human-written': human_requests}
        self.evaluation_sets = {
            name: tasks[:requested_counts[name]] for name, tasks in homework.items() if requested_counts[name]
        }

        self.local_model = None
        if provider == 'local':
            self.checkpoint_tasks = homework
            self.local_model = LocalWebShopModel.for_evaluation(self.checkpoint_tasks, config)
            path = self.local_model.run_dir
            self.session = EvaluationSession(
                provider, self.local_model.config, paths=(path / 'checkpoint.sqlite3', path),
                client_factory=self.local_model.client, saved_only=saved_only,
            )
        else:
            self.checkpoint_tasks = {DEMO_SET: [self.practice_request], **candidates}
            self.session = EvaluationSession(provider, config, saved_only=saved_only)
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
            self.practice_request, self.catalog, results_limit=self.session.config['results_limit'],
        )
        webshop.display_light_table(table)

    def show_prompt(self, method):
        """Display the first-turn input and an illustrative reply side by side."""
        prompt = webshop.format_agent_prompt(method, self.practice_request, self.catalog, self.session.config)
        excerpt, reply = _illustrate_agent_prompt(method, self.practice_request, prompt)
        _display_agent_example((('Prompt excerpt', excerpt), ('Illustrative reply', reply)), full_prompt=prompt)

    def evaluate(self, method):
        """Run or resume one agent and display its scores and a recorded reply."""
        try:
            episodes, _ = self.session.evaluate(
                self.evaluation_sets, self.catalog, [method], checkpoint_tasks=self.checkpoint_tasks,
                show_summary=False,
            )
        except KeyboardInterrupt:
            self.close()
            raise
        self.episodes[method] = episodes
        _display_agent_completion_results(episodes, self.evaluation_sets)
        self._show_recorded_reply(episodes)

    def _show_recorded_reply(self, episodes):
        """Show the first saved reply that has model text, without making any new calls."""
        for episode in episodes.to_dict('records'):
            for step in episode.get('trace') or []:
                text = (step.get('model_choice') or step.get('model_output') or '').strip()
                if text:
                    excerpt = text[:400].rstrip() + '…' if len(text) > 400 else text
                    _display_agent_example((
                        ('Evaluation request', f"{episode['id']} · {episode['instruction']}"),
                        (f"Recorded model reply · step {step['step']}", excerpt),
                    ))
                    return
        print('No model reply was recorded for this agent.')

    def show_results(self):
        """Compare all three agents in the notebook's presentation order."""
        agents = {'Reason-only': 'Reason-only', 'Act-only': 'Act', 'ReAct': 'ReAct'}
        episodes = {label: self.episodes.get(method, pd.DataFrame()) for label, method in agents.items()}
        display_completion_results(episodes, self.evaluation_sets)

    def explain_results(self):
        """Show the paired comparison and a recorded failure."""
        frames = [self.episodes[method] for method in ('Act', 'ReAct', 'Reason-only') if method in self.episodes]
        explain_results(frames, self.evaluation_sets)

    def close(self):
        """Release a local model started by this experiment."""
        if self.local_model is not None:
            self.local_model.close()


def _completion_metrics(episodes, planned):
    """Count full rewards and average the scored rewards below 1.0."""
    rewards = pd.Series(dtype=float)
    if not episodes.empty:
        rewards = episodes.loc[episodes['status'].ne('api_error'), 'reward'].dropna()
    incomplete = rewards.loc[rewards.lt(1.0)]
    return {
        'Tasks with full reward': f'{rewards.eq(1.0).sum()} / {planned}',
        'Average reward on incomplete tasks': f'{incomplete.mean():.3f}' if not incomplete.empty else '—',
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
    if not episodes.empty and {'provider', 'model'} <= set(episodes):
        for (provider, model), rows in episodes.groupby(['provider', 'model'], sort=False):
            print(f'Provider: {provider} | Model: {model}')
            _explain_provider_results(rows, task_sets)
    else:
        _explain_provider_results(episodes, task_sets)


def _explain_provider_results(episodes, task_sets):
    """Describe paired results from a single provider and model."""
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


def main():
    """Run a seeded, checkpointed experiment with one provider."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=2, choices=range(1, 17))
    parser.add_argument('--request-interval', type=float, default=REQUEST_INTERVAL,
                        help='Minimum seconds between request starts across all workers.')
    parser.add_argument('--export-only', action='store_true', help='Export the current checkpoint without API calls.')
    parser.add_argument('--provider', choices=PROVIDER_MODELS, default=PROVIDER)
    parser.add_argument('--mode', choices=EXPERIMENT_SIZES, default=DEFAULT_EXPERIMENT_MODE)
    args = parser.parse_args()
    checkpoint, output = provider_paths(args.provider)
    if args.export_only:
        export_checkpoint(checkpoint, output)
        return
    if not math.isfinite(args.request_interval) or args.request_interval < 0:
        parser.error('--request-interval must be a finite, nonnegative number.')
    catalog, practice_request, evaluation = _load_request_pool(EXPERIMENT_SIZES['full'][0])
    task_sets = {DEMO_SET: [practice_request], **evaluation}
    selected = {DEMO_SET: [practice_request], **select_experiment_tasks(evaluation, args.mode)}
    try:
        run_checkpointed(task_sets, catalog, checkpoint=checkpoint, output=output,
                         workers=args.workers, minimum_interval=args.request_interval,
                         provider=args.provider, config=model_config(args.provider),
                         selected_task_sets=selected)
    except ProviderQuotaExhausted as error:
        parser.exit(1, f'{error} The checkpoint is saved for a later resume.\n')
    except KeyboardInterrupt:
        parser.exit(130, 'Run interrupted. Completed episodes are saved in the checkpoint.\n')


if __name__ == '__main__':
    main()
