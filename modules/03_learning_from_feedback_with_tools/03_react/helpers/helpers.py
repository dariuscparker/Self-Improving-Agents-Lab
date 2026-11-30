"""Shared data preparation, agent evaluation, and display for the WebShop notebooks."""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path
from random import Random
import re
from tempfile import NamedTemporaryFile
import time

import pandas as pd
import requests

from .webshopenv import WebShopEnv, extract_price_limit, query_from_instruction

WEBSHOP_BASE_URL = (
    'https://huggingface.co/datasets/'
    'sparklabutah/timewarp-env-data/resolve/main/webshop'
)
WEBSHOP_FILES = (
    'items_shuffle_1000.json',
    'items_ins_v2_1000.json',
    'items_human_ins.json',
)

WEBSHOP_SEED = 233
GUIDED_NAVIGATION_POLICY = "guided-v1"

# Notebook setup and dataset loading


def _webshop_data_dir(data_dir):
    """Resolve the dataset cache path, defaulting to the directory beside this module."""
    return Path(__file__).resolve().parents[1] / 'data' if data_dir is None else Path(data_dir)


def download_webshop_data(data_dir=None, base_url=WEBSHOP_BASE_URL, files=WEBSHOP_FILES):
    """Download the 1,000-product WebShop JSON files if not already cached locally."""
    folder = _webshop_data_dir(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    missing = [name for name in files if not (folder / name).is_file()]
    if not missing:
        print('All required WebShop dataset files already exist locally. Skipping download.')
    else:
        print(f'Downloading {len(missing)} missing WebShop file(s)...')
        for name in missing:
            url = f'{base_url}/{name}'
            try:
                response = requests.get(url, timeout=120)
                response.raise_for_status()
                json.loads(response.content)
            except (requests.RequestException, ValueError) as error:
                raise RuntimeError(f'Could not download valid WebShop JSON for {name} from {url}.') from error
            destination = folder / name
            downloaded = NamedTemporaryFile(dir=destination.parent, delete=False)
            temporary_path = Path(downloaded.name)
            try:
                with downloaded:
                    downloaded.write(response.content)
                temporary_path.replace(destination)
            finally:
                temporary_path.unlink(missing_ok=True)
            print(f'  Downloaded: {name}')
    for name in files:
        size_mb = (folder / name).stat().st_size / 1e6
        print(f'  {name}: {size_mb:.2f} MB')
    return folder


def load_webshop_raw(data_dir=None):
    """Load the three raw WebShop JSON artifacts from `data_dir`."""
    folder = _webshop_data_dir(data_dir)
    data = []
    for name in WEBSHOP_FILES:
        path = folder / name
        try:
            data.append(json.loads(path.read_text(encoding='utf8')))
        except ValueError as error:
            raise ValueError(f'Could not read valid WebShop JSON from {path}.') from error
    raw_products, raw_attributes, raw_instructions = data
    assert isinstance(raw_products, list) and len(raw_products) > 0
    assert isinstance(raw_attributes, dict)
    assert isinstance(raw_instructions, dict)
    return raw_products, raw_attributes, raw_instructions


# Catalog normalization

_PRICE_RE = re.compile(r'\$\s*([\d,]+(?:\.\d+)?)')



def parse_price(pricing_text):
    """Extract the first numeric dollar amount from a WebShop pricing string."""
    match = _PRICE_RE.search(str(pricing_text or ''))
    return float(match.group(1).replace(',', '')) if match else None


def parse_customization_options(raw_options):
    """Normalize WebShop `customization_options` into `{option_name: [values]}`."""
    if not isinstance(raw_options, dict):
        return {}
    cleaned = {}
    for opt_name, raw_values in raw_options.items():
        key = str(opt_name).strip().lower()
        if isinstance(raw_values, str):
            candidates = [raw_values]
        elif isinstance(raw_values, list):
            candidates = raw_values
        else:
            continue
        vals, seen = [], set()
        for item in candidates:
            if isinstance(item, dict):
                val = item.get('value') or item.get('name') or item.get('label') or ''
            else:
                val = item
            text = re.sub(r'\s+', ' ', str(val or '')).strip()
            if text and text.casefold() not in seen:
                seen.add(text.casefold())
                vals.append(text)
        if key and vals:
            cleaned[key] = vals
    return cleaned


def _clean_description(raw_product):
    """Combine the available description fields into one searchable string."""
    parts = []
    full = str(raw_product.get('full_description') or '').strip()
    if full:
        parts.append(full)
    small = raw_product.get('small_description')
    if isinstance(small, list):
        parts.extend(str(s).strip() for s in small if str(s).strip())
    elif isinstance(small, str) and small.strip():
        parts.append(small.strip())
    return re.sub(r'\s+', ' ', ' '.join(parts)).strip()


def normalize_products(raw_products, raw_attributes=None):
    """Convert raw WebShop product dicts into uniform records for the simulator."""
    raw_attributes = raw_attributes or {}
    normalized = []
    seen_ids = set()
    for item in raw_products:
        pid = str(item.get('asin') or '').strip()
        title = re.sub(r'\s+', ' ', str(item.get('name') or '')).strip()
        if not pid or not title or pid in seen_ids:
            continue
        seen_ids.add(pid)
        attr_entry = raw_attributes.get(pid, {})
        attrs = attr_entry.get('attributes', []) if isinstance(attr_entry, dict) else []
        price_text = str(item.get('pricing') or '').strip()
        normalized.append({
            'id': pid,
            'title': title,
            'category': str(item.get('category') or '').strip(),
            'product_category': str(item.get('product_category') or '').strip(),
            'price_text': price_text or 'N/A',
            'price': parse_price(price_text),
            'description': _clean_description(item),
            'options': parse_customization_options(item.get('customization_options')),
            'attributes': [str(a).strip() for a in attrs if str(a).strip()],
            'query': str(item.get('query') or '').strip(),
        })
    return normalized


# Shopping tasks and experiment splits


def _match_required_options(entry, product_options):
    """Align ground-truth human option strings with options actually present on the item."""
    if not product_options:
        return {}
    required = {}
    for raw_opt in entry.get('options') or []:
        text = str(raw_opt)
        if ':' in text:
            opt_name, opt_val = [part.strip() for part in text.split(':', 1)]
            opt_name_l = opt_name.lower()
            if opt_name_l in product_options:
                match = next(
                    (v for v in product_options[opt_name_l] if v.casefold() == opt_val.casefold()),
                    None,
                )
                if match:
                    required[opt_name_l] = match
    if not required:
        for opt_val in entry.get('instruction_options') or []:
            val_cf = str(opt_val).strip().casefold()
            for opt_name, values in product_options.items():
                match = next((v for v in values if v.casefold() == val_cf), None)
                if match and opt_name not in required:
                    required[opt_name] = match
    return required


def build_goals(products, raw_instructions, raw_attributes=None, max_goals=None, *, requested_options_only=False):
    """Create deterministic evaluation tasks from human instructions matching `products`."""
    by_id = {p['id']: p for p in products}
    raw_attributes = raw_attributes or {}
    matched_asins = sorted(set(by_id) & set(raw_instructions))
    goals = []
    for asin in matched_asins:
        entries = raw_instructions.get(asin) or []
        entry = next((e for e in entries if isinstance(e, dict) and str(e.get('instruction', '')).strip()), None)
        if not entry:
            continue
        target_attrs = entry.get('instruction_attributes') or []
        instruction = re.sub(r'\s+', ' ', str(entry['instruction'])).strip()
        option_labels = entry
        if requested_options_only:
            option_labels = {'instruction_options': entry.get('instruction_options')}
        goals.append({
            'id': f'WS-{len(goals) + 1:02d}',
            'target_id': asin,
            'instruction': instruction,
            'target_attributes': [str(a).strip() for a in target_attrs if str(a).strip()],
            'required_options': _match_required_options(option_labels, by_id[asin]['options']),
            'price_limit': extract_price_limit(instruction),
            'source': 'human',
        })
        if max_goals is not None and len(goals) >= max_goals:
            break
    return goals


def build_synthetic_goals(products, raw_attributes, seed):
    """Expand metadata templates over the local simulator's selectable options."""
    rng = Random(seed)
    goals = []
    for item in sorted(products, key=lambda row: row['id']):
        metadata = raw_attributes.get(item['id'], {})
        template = str(metadata.get('instruction') or '').strip().rstrip('.')
        attributes = metadata.get('instruction_attributes') or []
        if not template or not attributes:
            continue
        price = item['price']
        thresholds = [limit for limit in range(10, 1000, 10) if price is not None and limit > price][:4]
        price_limit = max(rng.sample(thresholds, 2)) if len(thresholds) >= 2 else None
        budget_text = f', with a maximum price of ${price_limit}' if price_limit is not None else ''
        names = sorted(item['options'])
        # Each available combination of options becomes a separate shopping request.
        for combination in product(*(item['options'][name] for name in names)):
            options = dict(zip(names, combination))
            option_text = ', '.join(f'{name}: {value}' for name, value in options.items())
            option_text = f' with {option_text}' if option_text else ''
            goals.append({
                'id': f'SYN-{len(goals) + 1:05d}',
                'instruction': f'{template}{option_text}{budget_text}.',
                'target_id': item['id'],
                'target_attributes': attributes,
                'required_options': options,
                'price_limit': price_limit,
                'source': 'synthetic',
            })
    return goals


def prepare_webshop_pool(products, attributes, *, seed=WEBSHOP_SEED):
    """Prepare the same searchable listings and synthetic requests for both notebooks."""
    if isinstance(products, pd.DataFrame):
        # Recover source records from the EDA frame without stringifying missing fields.
        products = products.astype(object).where(products.notna(), None).to_dict('records')
    catalog = normalize_products(products, attributes)
    return catalog, build_synthetic_goals(catalog, attributes, seed)


def split_synthetic_goals(goals, development_count, evaluation_count, seed):
    """Draw reproducible, disjoint task splits from the synthetic pool."""
    sampled = Random(seed).sample(goals, development_count + evaluation_count)
    return sampled[:development_count], sampled[development_count:]


def prepare_experiment_task_sets(
    synthetic_tasks, catalog, instructions, attributes, development_count,
    evaluation_count, seed, *, matched_human_count,
):
    """Prepare the development and held-out request sets."""
    development, synthetic_held_out = split_synthetic_goals(
        synthetic_tasks, development_count, evaluation_count, seed,
    )
    human_tasks = build_goals(catalog, instructions, attributes, requested_options_only=True)
    if len(human_tasks) != matched_human_count:
        raise ValueError('Every matched human request needs an evaluation goal.')
    return development, {'Synthetic held-out': synthetic_held_out, 'Human-written': human_tasks}


# Dataset joins and exploration


def product_attributes_frame(attributes):
    """Turn attribute records keyed by product ID into rows with an ASIN column."""
    return pd.DataFrame.from_dict(attributes, orient='index').rename_axis('asin').reset_index()


def flatten_human_requests(instructions):
    """Make one row per human request and retain its reference product ID."""
    return pd.DataFrame([
        {'asin': asin, **record}
        for asin, records in instructions.items()
        for record in records
    ])


def match_catalog_requests(requests_frame, catalog):
    """Keep human requests whose reference products are in the catalog."""
    return requests_frame.loc[requests_frame['asin'].isin(catalog['asin'])].copy()


def summarize_catalog_quality(products, attributes, parsed_prices):
    """Count populated catalog fields and express each count as a percentage."""
    has_multiple_prices = products['pricing'].fillna('').astype(str).str.count(_PRICE_RE).gt(1)
    has_description = products['full_description'].fillna('').astype(str).str.strip().ne('')
    has_options = products['customization_options'].map(lambda value: isinstance(value, dict) and bool(value))
    has_attributes = attributes['attributes'].map(lambda value: isinstance(value, list) and bool(value))
    catalog_size = len(products)
    metrics = [
        ('Unique product ASINs', products['asin'].nunique(), catalog_size),
        ('Products with parseable price', parsed_prices.notna().sum(), catalog_size),
        ('Products with multiple dollar amounts', has_multiple_prices.sum(), catalog_size),
        ('Products with full_description', has_description.sum(), catalog_size),
        ('Products with customization_options', has_options.sum(), catalog_size),
        ('Catalog ASINs with non-empty attributes', has_attributes.sum(), len(attributes)),
    ]
    return pd.DataFrame([
        {'metric': label, 'count': int(count), 'pct': round(100 * count / total, 1)}
        for label, count, total in metrics
    ])


# Notebook displays


def display_light_table(frame):
    """Display a DataFrame with the notebook's light palette."""
    from IPython.display import display

    style = """
<style>
table.webshop-light-table {
    background-color: #ffffff;
    color: #182536;
    border-collapse: collapse;
}
table.webshop-light-table th, table.webshop-light-table td {
    border: 1px solid #c7d3e1;
    padding: 6px 10px;
}
table.webshop-light-table thead th { background-color: #e0f3f2; color: #135d60; }
table.webshop-light-table tbody tr:nth-child(odd) { background-color: #ffffff; }
table.webshop-light-table tbody tr:nth-child(even) { background-color: #f5f8fc; }
</style>
"""
    display({
        'text/html': style + frame.to_html(classes='webshop-light-table', border=0),
        'text/plain': frame.to_string(),
    }, raw=True)


def preview_synthetic_requests(tasks, limit=2):
    """Show the size of the synthetic pool and a few requests without their answer keys."""
    print(f'Local synthetic task pool: {len(tasks):,}')
    for task in tasks[:limit]:
        print(f"{task['id']}  {task['instruction']}")


def plot_catalog_overview(category_counts, parsed_prices):
    """Show catalog category counts and prices through the 95th percentile."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    panel = '#ffffff'
    text = '#182536'
    muted = '#43536a'
    teal = '#197477'
    purple = '#7354ad'
    amber = '#985411'
    fig, (category_axis, price_axis) = plt.subplots(
        1, 2, figsize=(11, 4.3), facecolor='#f5f8fc',
    )
    fig.subplots_adjust(left=0.13, right=0.96, bottom=0.19, top=0.78, wspace=0.42)
    for axis, title, grid_axis in (
        (category_axis, 'Products by category', 'x'),
        (price_axis, 'Price distribution', 'y'),
    ):
        axis.set_facecolor(panel)
        axis.set_title(title, loc='left', color=text, fontsize=15, fontweight='bold', pad=29)
        axis.set_axisbelow(True)
        axis.grid(axis=grid_axis, color='#a5b3c6', alpha=0.45, linewidth=0.7)
        axis.tick_params(colors=muted, labelsize=10, length=0, pad=7)
        for spine in axis.spines.values():
            spine.set_visible(False)

    categories = category_counts.sort_values('count', ascending=True)
    bars = category_axis.barh(
        categories['category'].str.title(), categories['count'], color=teal, height=0.58,
    )
    category_axis.bar_label(bars, fmt='%d', padding=7, color=text, fontsize=10)
    category_axis.margins(x=0.20)
    category_axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    category_axis.set_xlabel('Products', color=muted, labelpad=9)
    category_axis.text(
        0, 1.035, f"{categories['count'].sum():,} products with category labels",
        transform=category_axis.transAxes, color=muted, fontsize=10,
    )

    prices = parsed_prices.dropna()
    if prices.empty:
        price_axis.set_xticks([])
        price_axis.set_yticks([])
        price_axis.text(
            0.5, 0.5, 'No parseable prices', transform=price_axis.transAxes,
            ha='center', va='center', color=muted,
        )
    else:
        cap = prices.quantile(0.95)
        median = prices.median()
        price_axis.hist(prices[prices <= cap], bins=25, color=purple, edgecolor=panel)
        price_axis.axvline(
            median, color=amber, linestyle='--', linewidth=1.8, label=f'Median: ${median:,.2f}',
        )
        price_axis.legend(loc='upper right', frameon=False, labelcolor=text)
        price_axis.text(
            0, 1.035, f'Prices through the 95th percentile (${cap:,.2f})',
            transform=price_axis.transAxes, color=muted, fontsize=10,
        )
        price_axis.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        price_axis.set_xlabel('Price (USD)', color=muted, labelpad=9)
        price_axis.set_ylabel('Products', color=muted, labelpad=9)

    plt.show()


# Practice checkout


def choose_first_options(env):
    """Select and report the first value in each option group on the open listing."""
    for name, values in env.products[env.current]['options'].items():
        choice = values[0]
        env.step(f'click[{choice}]')
        print(f'Picked {name}: {choice}')


def run_practice_checkout(goal, catalog, *, results_limit, search_features=()):
    """Walk through one checkout with a fixed policy and print the store responses."""
    store = WebShopEnv(catalog, results_limit=results_limit, search_features=search_features)
    print(store.reset(goal))

    search_action = f"search[{_evaluation_query(goal, store)}]"
    results, _, _, _ = store.step(search_action)
    print(f'\n{search_action}\n{results}')
    if not store.results:
        return store

    open_action = f'click[{store.results[0]}]'
    item, _, _, _ = store.step(open_action)
    print(f'\n{open_action}\n{item}\n')
    choose_first_options(store)

    confirmation, _, _, _ = store.step('click[Buy Now]')
    print(f'\nclick[Buy Now]\n{confirmation}')
    return store


# Agent episode records and action parsing


def _episode_summary(env, method, goal, status, trace, seconds=0.0, tokens=None):
    """Record a shopping attempt's outcome, action trace, and model usage."""
    last = env.history[-1] if env.history else {}
    return {
        'id': goal['id'],
        'instruction': goal['instruction'],
        'method': method,
        'reward': last.get('reward', 0.0) if env.done else 0.0,
        'exact_match': last.get('exact_match', 0.0) if env.done else 0.0,
        'status': status,
        'steps': env.steps,
        'invalid_actions': env.invalid,
        'purchased_id': env.current if env.done else None,
        'target_id': goal['target_id'],
        'selection': dict(env.selected),
        'latency_s': seconds,
        'tokens': tokens,
        'trace': trace,
    }


_ACTION_RE = re.compile(r'(?im)^\s*Action(?:\s+\d+)?\s*:\s*(search|click)\[(.*?)\]\s*$')
_ACTION_LINE_RE = re.compile(r'(?im)^[ \t]*Action(?:[ \t]+\d+)?[ \t]*:')
_THOUGHT_RE = re.compile(r'(?im)^\s*Thought(?:\s+\d+)?\s*:\s*(.+)$')


def parse_thought_and_action(raw):
    """Extract optional `Thought:` line and `Action: search[...]|click[...]` from LLM output."""
    text = str(raw or '')
    thought_m = _THOUGHT_RE.search(text)
    action_m = _ACTION_RE.search(text)
    thought = thought_m.group(1).strip() if thought_m else None
    action = None
    if action_m and len(_ACTION_LINE_RE.findall(text)) == 1:
        action = f'{action_m.group(1).lower()}[{action_m.group(2).strip()}]'
    return thought, action


# Model client


class ModelRequestError(RuntimeError):
    """A model request failed after the allowed retries."""

    def __init__(self, message, *, stop_run=False):
        super().__init__(message)
        self.stop_run = stop_run


def ask_model(client, system, prompt, cfg, *, usage_record=None):
    """Send a chat request and return the response text, token count, and elapsed time."""
    from openai import APIConnectionError, APIStatusError

    start = time.perf_counter()
    for attempt in range(3):
        try:
            response = client.chat.completions.create(
                model=cfg['model'],
                temperature=cfg['temperature'],
                max_tokens=cfg['max_output_tokens'],
                messages=[
                    {'role': 'system', 'content': system},
                    {'role': 'user', 'content': prompt},
                ],
            )
            usage = getattr(response, 'usage', None)
            used = getattr(usage, 'total_tokens', None) if usage else None
            if usage_record is not None and usage:
                usage_record['input_tokens'] = getattr(usage, 'prompt_tokens', None)
                usage_record['output_tokens'] = getattr(usage, 'completion_tokens', None)
            text = (response.choices[0].message.content or '').strip()
            return text, used, time.perf_counter() - start
        except (APIConnectionError, APIStatusError) as error:
            status = getattr(error, 'status_code', None)
            retryable = status is None or status in (408, 409, 429) or status >= 500
            if not retryable or attempt == 2:
                message = f'HTTP {status}' if status is not None else type(error).__name__
                raise ModelRequestError(message, stop_run=status in (401, 403, 404)) from error
            retry_after = getattr(getattr(error, 'response', None), 'headers', {}).get('retry-after', '')
            delay = float(retry_after) if retry_after.replace('.', '', 1).isdigit() else 2 ** attempt
            time.sleep(min(60, max(1, delay)))


# Agent prompts and policies


_REACT_EXAMPLE = (
    'Example:\n'
    'Instruction: i need a black wireless mouse under $30\n'
    'Observation: Shopping home. Available: search[query]\n'
    'Action: search[black wireless mouse]\n'
    'Observation: Search results. Click a bracketed product ID:\n'
    '[B001] Wired Gaming Mouse | $19.99 (electronics)\n'
    '[B002] Slim Wireless Optical Mouse | $24.99 (electronics)\n'
    '[Back to Search]\n'
    'Thought: B001 is wired; inspect B002 which is wireless and under $30.\n'
    'Action: click[B002]\n'
    'Observation: Item [B002] Slim Wireless Optical Mouse | $24.99 | Category: electronics\n'
    'color: [silver] [black]\n'
    'Selected: {}\n'
    '[Description] [Buy Now] [Back to Results] [Back to Search]\n'
    'Action: click[black]\n'
    'Observation: Selected color: black ...\n'
    'Action: click[Buy Now]'
)

_ACT_EXAMPLE = (
    'Example:\n'
    'Instruction: i need a black wireless mouse under $30\n'
    'Observation: Shopping home. Available: search[query]\n'
    'Action: search[black wireless mouse]\n'
    'Observation: Search results. Click a bracketed product ID:\n'
    '[B001] Wired Gaming Mouse | $19.99 (electronics)\n'
    '[B002] Slim Wireless Optical Mouse | $24.99 (electronics)\n'
    '[Back to Search]\n'
    'Action: click[B002]\n'
    'Observation: Item [B002] Slim Wireless Optical Mouse | $24.99 | Category: electronics\n'
    'color: [silver] [black]\n'
    'Selected: {}\n'
    '[Description] [Buy Now] [Back to Results] [Back to Search]\n'
    'Action: click[black]\n'
    'Observation: Selected color: black ...\n'
    'Action: click[Buy Now]'
)


_SHOPPING_RULES = (
    'You operate a SIMULATED e-commerce store. '
    'Only observations show real products, prices, and clickable options. '
    'Output exactly one Action per turn using search[words] or click[visible label]. '
    'Use click[Back to Results] to compare another item or click[Back to Search] to search again. '
    'Verify required options and price constraints before click[Buy Now].'
)
_AGENT_INSTRUCTIONS = {
    'Act': 'Output only one "Action: ..." line per turn; do not include Thought or extra text.',
    'ReAct': (
        'For a decision that needs planning or comparing listings, write one short Thought: line before Action. '
        'For routine clicks, output only the Action line.'
    ),
    'Reason-only': (
        'Choose a product and its options to satisfy the shopping request. '
        'Use only the candidates shown. Return a JSON object with an asin string '
        'and an options object mapping option names to listed values. Use {} for no options.'
    ),
}


_NAVIGATION_RULES = (
    'Open a promising listing before issuing another search. Use the listing page to check its options. '
    'If the results are unsuitable, change the product terms rather than repeating the same query. '
    'Use the remaining turns to select the requested options and check out if a suitable listing is open. '
    'Use the current page and visited listing IDs to decide what to inspect next.'
)


def agent_prompt_instructions(mode):
    """Return the policy-specific instruction included in the actual model prompt."""
    if mode not in _AGENT_INSTRUCTIONS:
        raise ValueError(f'Unknown method: {mode}')
    return _AGENT_INSTRUCTIONS[mode]


def _agent_system(mode):
    """Build the system prompt for the selected agent policy."""
    instructions = agent_prompt_instructions(mode)
    if mode == 'Reason-only':
        return instructions
    example = _REACT_EXAMPLE if mode == 'ReAct' else _ACT_EXAMPLE
    return '\n\n'.join((_SHOPPING_RULES, _NAVIGATION_RULES, instructions, example))


def _reason_candidate_prompt(goal, env):
    """Show Reason-only the current search results and their available options."""
    candidates = [
        {
            'asin': item['id'], 'title': item['title'], 'price': item['price_text'],
            'description': item['description'][:320], 'options': item['options'],
        }
        for item in (env.products[asin] for asin in env.results)
    ]
    return json.dumps({'instruction': goal['instruction'], 'candidates': candidates}, ensure_ascii=False)


def evaluation_env(products, cfg):
    """Use the same search configuration for every agent and prompt preview."""
    return WebShopEnv(products, results_limit=cfg['results_limit'], search_features=cfg.get('search_features', ()))


def _evaluation_query(goal, env):
    """Derive the one-shot query from the public request."""
    return query_from_instruction(goal['instruction'], normalize='normalization' in env.search_features)


def _logged_model_call(client, system, prompt, cfg, entry, trace):
    """Optionally retain prompts for auditing, including the last attempted call on error."""
    entry['prompt_chars'] = len(system) + len(prompt)
    if cfg.get('capture_prompts'):
        entry['model_input'] = {'system': system, 'user': prompt}
    try:
        reply, tokens, seconds = ask_model(client, system, prompt, cfg, usage_record=entry)
    except ModelRequestError as error:
        entry['model_error'] = str(error)
        error.trace = trace + [entry]
        raise
    entry['model_tokens'] = tokens
    return reply, tokens, seconds


def format_agent_prompt(mode, goal, products, cfg):
    """Show the system prompt and first user message for a local example, without an API call."""
    system = _agent_system(mode)
    env = evaluation_env(products, cfg)
    env.reset(goal)
    if mode == 'Reason-only':
        query = _evaluation_query(goal, env)
        env.step(f'search[{query}]')
        user = _reason_candidate_prompt(goal, env) if env.results else 'No model call: the search found no listings.'
    else:
        user = ShoppingMemory().prompt(goal, env.observation(), [], cfg['max_steps'])
    return f'SYSTEM PROMPT\n{system}\n\nFIRST USER MESSAGE\n{user}'


def reason_only_episode(goal, client, cfg, products):
    """Make one model choice from a fixed set of search results, with no feedback loop."""
    method = 'Reason-only'
    env = evaluation_env(products, cfg)
    env.reset(goal)
    query = _evaluation_query(goal, env)
    env.step(f'search[{query}]')
    env.history[-1]['result_ids'] = list(env.results)
    if not env.results:
        return _episode_summary(env, method, goal, 'no_results', env.history)

    system = _agent_system(method)
    prompt = _reason_candidate_prompt(goal, env)
    search_entry = env.history[-1]
    response, tokens, seconds = _logged_model_call(client, system, prompt, cfg, search_entry, env.history[:-1])
    env.history[-1]['model_choice'] = response
    try:
        choice = json.loads(response)
    except json.JSONDecodeError:
        choice = None
    asin = choice.get('asin') if isinstance(choice, dict) else None
    options = choice.get('options') if isinstance(choice, dict) else None
    if asin not in env.results or not isinstance(options, dict) or any(
        value not in env.products[asin]['options'].get(name, []) for name, value in options.items()
    ):
        env.invalid += 1
        return _episode_summary(env, method, goal, 'invalid_choice', env.history, seconds, tokens)

    actions = [f'click[{asin}]', *(f'click[{value}]' for value in options.values()), 'click[Buy Now]']
    for action in actions[:max(0, cfg['max_steps'] - env.steps)]:
        env.step(action)
    status = 'finished' if env.done else 'step_limit'
    return _episode_summary(env, method, goal, status, env.history, seconds, tokens)


def shorten_observation(observation, limit):
    """Shorten listing descriptions while preserving search results and action labels."""
    excess = len(observation) - limit
    if excess <= 0:
        return observation
    lines = observation.split('\n')
    for index, line in enumerate(lines):
        if line.startswith('Description: '):
            prefix = 'Description: '
            keep = max(len(prefix), len(line) - excess - 3)
            lines[index] = line[:keep] + '...'
            break
    return '\n'.join(lines)


class ShoppingMemory:
    """Remember the searches, visible result sets, and opened listings in one episode."""

    def __init__(self):
        self.queries = {}
        self.result_sets = set()
        self.opened = []
        self.searches_since_opening = 0

    def observe(self, action, previous_page, env, observation, valid):
        """Flag a repeated search and give the model a concrete next decision."""
        repeated = False
        opened = None
        if not valid:
            observation += f'\nCurrent page:\n{env.observation()}'
        elif action.startswith('search['):
            query = action[len('search['):-1]
            words = frozenset(re.findall(r'[a-z0-9]+', query.casefold()))
            results = frozenset(env.results)
            repeated = words in self.queries or results in self.result_sets
            self.queries.setdefault(words, query)
            self.result_sets.add(results)
            self.searches_since_opening += 1
            if repeated and results:
                observation += ('\nThis search returned listings you have already seen. '
                                'Open a promising listing now, or try different product terms if none fit.')
            elif repeated:
                observation += '\nThis search still returned no listings. Try different product terms.'
            elif results and self.searches_since_opening >= 2:
                observation += (f'\nYou have searched {self.searches_since_opening} times without opening a listing. '
                                'Open a promising listing now to check its details and options.')
        elif previous_page == 'results' and env.page == 'item':
            opened = env.current
            self.searches_since_opening = 0
            if opened not in self.opened:
                self.opened.append(opened)
        return observation, repeated, opened

    def prompt(self, goal, observation, trace, remaining):
        """Keep the latest store feedback and recent decisions in view."""
        queries = ', '.join(self.queries.values()) or 'None'
        listings = ', '.join(self.opened) or 'None'
        recent = '\n'.join(f"Turn {item['step']}: {item['model_output']}" for item in trace[-2:]) or 'None'
        return (
            f"Instruction: {goal['instruction']}\nTurns remaining, including this one: {remaining}\n"
            f"Searches already tried: {queries}\nListing IDs inspected: {listings}\n"
            f"Recent decisions:\n{recent}\nObservation: {observation}\nNext step:"
        )


def model_episode(goal, mode, client, cfg, products):
    """Run one live-model episode on `WebShopEnv`."""
    if mode == 'Reason-only':
        return reason_only_episode(goal, client, cfg, products)

    env = evaluation_env(products, cfg)
    env.reset(goal)
    observation = env.observation()
    memory = ShoppingMemory()
    total_tokens, usage_seen, seconds, status = 0, True, 0.0, 'step_limit'
    trace = []
    system_prompt = _agent_system(mode)
    for step in range(1, cfg['max_steps'] + 1):
        remaining = cfg['max_steps'] - step + 1
        prompt = memory.prompt(goal, observation, trace, remaining)
        entry = {'step': step, 'remaining_turns': remaining, 'listing_before': env.current}
        raw, used, latency = _logged_model_call(client, system_prompt, prompt, cfg, entry, trace)
        seconds += latency
        if used is None:
            usage_seen = False
        else:
            total_tokens += used
        # The model supplies text. The simulator executes the parsed command.
        thought, action = parse_thought_and_action(raw)
        previous_page = env.page
        if action:
            obs, _, done, info = env.step(action)
            valid = info['valid']
        else:
            obs = 'Invalid format. Output one line starting with Action: search[...] or Action: click[...].'
            done, valid = False, False
            env.invalid += 1
            env.steps += 1
        obs, repeated, opened = memory.observe(action, previous_page, env, obs, valid)
        observation = shorten_observation(obs, cfg['observation_chars'])
        entry.update({
            'thought': thought,
            'model_output': raw,
            'action': action,
            'observation': observation,
            'valid': valid,
            'repeated_search': repeated,
            'opened_listing': opened,
            'page_before': previous_page,
            'page_after': env.page,
            'listing_after': env.current,
            'selected_options': dict(env.selected),
        })
        if valid and action.startswith('search['):
            entry['result_ids'] = list(env.results)
        trace.append(entry)
        if done:
            status = 'finished'
            break
    return _episode_summary(
        env, mode, goal, status, trace,
        seconds=seconds, tokens=total_tokens if usage_seen else None,
    )


# Trace formatting


def format_trace(row, max_obs_chars=240):
    """Return a clean human-readable Thought -> Action -> Observation transcript."""
    lines = [
        f"Task {row['id']} [{row['method']}] | Reward: {row['reward']} | Exact Match: {row['exact_match']}",
        f"Instruction: {row['instruction']}",
        '-' * 72,
    ]
    if row.get('status') == 'api_error':
        lines.append(f"API error: {row.get('error', 'No error details returned.')}")
        return '\n'.join(lines)
    for step in row.get('trace') or []:
        lines.append(f"Step {step['step']} (valid={step['valid']}):")
        if step.get('thought'):
            lines.append(f"  Thought: {step['thought']}")
        lines.append(f"  Action:  {step.get('action')}")
        obs = str(step.get('observation', '')).replace('\n', ' | ')
        if len(obs) > max_obs_chars:
            obs = obs[:max_obs_chars] + '...'
        lines.append(f"  Obs:     {obs}")
        if step.get('model_choice'):
            lines.append(f"  Model choice: {step['model_choice']}")
    return '\n'.join(lines)
