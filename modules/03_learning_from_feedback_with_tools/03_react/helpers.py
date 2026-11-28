"""Shared data exploration, shopping simulator, and hosted-agent evaluation helpers."""
from __future__ import annotations

from collections import Counter
from itertools import product
import json
import math
import os
from pathlib import Path
from random import Random
import re
from tempfile import NamedTemporaryFile
import time

import pandas as pd
import requests

WEBSHOP_BASE_URL = (
    'https://huggingface.co/datasets/'
    'sparklabutah/timewarp-env-data/resolve/main/webshop'
)
WEBSHOP_FILES = (
    'items_shuffle_1000.json',
    'items_ins_v2_1000.json',
    'items_human_ins.json',
)

_ACTION_RE = re.compile(r'(?im)^\s*Action(?:\s+\d+)?\s*:\s*(search|click)\[(.*?)\]\s*$')
_THOUGHT_RE = re.compile(r'(?im)^\s*Thought(?:\s+\d+)?\s*:\s*(.+)$')
_PRICE_RE = re.compile(r'\$\s*([\d,]+(?:\.\d+)?)')
_PRICE_LIMIT_RE = re.compile(
    r'(?:less than|under|below|cheaper than|lower than|at most|<=)\s*\$?\s*(\d+(?:\.\d+)?)',
    flags=re.I,
)
_SEARCH_STOP = set(
    'a an the i m s t re ve ll d me my we you with for in on of to and or buy find get need look '
    'looking want would like product item something that is are be under below less than price'.split()
)


def words(text):
    """Lowercase alphanumeric tokenization."""
    return re.findall(r'[a-z0-9]+', str(text).lower())


def _webshop_data_dir(data_dir):
    return Path(__file__).resolve().parent / 'data' if data_dir is None else Path(data_dir)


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


def extract_price_limit(instruction):
    """Extract an explicit upper price constraint from a shopping instruction, if any."""
    match = _PRICE_LIMIT_RE.search(str(instruction or ''))
    return float(match.group(1)) if match else None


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
        target_attrs = entry.get('instruction_attributes') or entry.get('attributes') or []
        if not target_attrs and isinstance(raw_attributes.get(asin), dict):
            target_attrs = raw_attributes[asin].get('attributes', [])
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


def split_synthetic_goals(goals, development_count, evaluation_count, seed):
    """Draw reproducible, disjoint task splits from the synthetic pool."""
    sampled = Random(seed).sample(goals, development_count + evaluation_count)
    return sampled[:development_count], sampled[development_count:]


def compute_dataset_alignment(raw_products, raw_instructions):
    """Return deterministic alignment counts between the 1k catalog and human instructions."""
    catalog_asins = {str(p.get('asin', '')).strip() for p in raw_products if p.get('asin')}
    instruction_asins = {str(k).strip() for k in raw_instructions.keys()}
    matched = sorted(catalog_asins & instruction_asins)
    missing = sorted(catalog_asins - instruction_asins)
    return {
        'catalog_asins': len(catalog_asins),
        'instruction_asins_total': len(instruction_asins),
        'matched_asins': matched,
        'missing_asins': missing,
    }


def connect_webshop_data(products, attributes, matched_instructions):
    """Join matched requests to catalog details and optional product metadata by ASIN."""
    assert products['asin'].is_unique, 'Expected unique product ASINs'
    assert attributes['asin'].is_unique, 'Expected unique attribute ASINs'

    product_columns = [
        'asin', 'name', 'category', 'product_category', 'pricing',
        'full_description', 'customization_options',
    ]
    attribute_columns = attributes[['asin', 'attributes', 'instruction']].rename(
        columns={'attributes': 'product_attributes', 'instruction': 'template_instruction'}
    )
    connected = (
        matched_instructions
        .merge(products[product_columns], on='asin', how='inner')
        .merge(attribute_columns, on='asin', how='left')
    )
    assert len(connected) == len(matched_instructions), 'Expected a catalog product for every matched request'
    return connected


def build_matched_human_frame(products, attributes, instructions):
    """Join every human request with a reference product in the small catalog."""
    catalog = pd.DataFrame(products)
    metadata = pd.DataFrame.from_dict(attributes, orient='index').rename_axis('asin').reset_index()
    requests_frame = pd.DataFrame([
        {'asin': asin, **record}
        for asin, records in instructions.items()
        for record in records
    ])
    matched = requests_frame.loc[requests_frame['asin'].isin(catalog['asin'])].copy()
    return connect_webshop_data(catalog, metadata, matched)


def load_webshop_experiment_data(data_dir=None):
    """Load the shared WebShop files and build the experiment's joined request table."""
    products, attributes, instructions = load_webshop_raw(download_webshop_data(data_dir))
    connected = build_matched_human_frame(products, attributes, instructions)
    return products, attributes, instructions, connected


def summarize_catalog_quality(products, attributes, parsed_prices):
    """Count populated catalog fields and express each count as a percentage."""
    has_range = products['pricing'].fillna('').astype(str).str.contains('-')
    has_description = products['full_description'].fillna('').astype(str).str.strip().ne('')
    has_options = products['customization_options'].map(lambda value: isinstance(value, dict) and bool(value))
    has_attributes = attributes['attributes'].map(lambda value: isinstance(value, list) and bool(value))
    catalog_size = len(products)
    metrics = [
        ('Unique product ASINs', products['asin'].nunique(), catalog_size),
        ('Products with parseable price', parsed_prices.notna().sum(), catalog_size),
        ('Products with price range string', has_range.sum(), catalog_size),
        ('Products with full_description', has_description.sum(), catalog_size),
        ('Products with customization_options', has_options.sum(), catalog_size),
        ('Catalog ASINs with non-empty attributes', has_attributes.sum(), len(attributes)),
    ]
    return pd.DataFrame([
        {'metric': label, 'count': int(count), 'pct': round(100 * count / total, 1)}
        for label, count, total in metrics
    ])


def print_instruction_summary(connected):
    """Print instruction coverage, request lengths, and the number with options."""
    per_asin = connected.groupby('asin').size()
    word_counts = connected['instruction'].astype(str).str.split().str.len()
    has_options = connected['options'].map(lambda value: isinstance(value, list) and bool(value))
    print(
        f'Matched instructions per ASIN (min / median / max): '
        f'{per_asin.min()} / {per_asin.median():.1f} / {per_asin.max()}'
    )
    print(
        f'Instruction word count (min / median / max): '
        f'{word_counts.min()} / {word_counts.median():.1f} / {word_counts.max()}'
    )
    print(f'Matched instructions specifying product options: {has_options.sum()}/{len(connected)}')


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


def plot_searchable_catalog(products):
    """Show the category mix and parsed prices for the simulator's listings."""
    listings = pd.DataFrame(products, columns=['category', 'price'])
    category_counts = listings.groupby('category').size().reset_index(name='count')
    plot_catalog_overview(category_counts, listings['price'])


def _listed_option_values(raw_options):
    """Extract lowercase values from the catalog's list-valued option fields."""
    values = set()
    if not isinstance(raw_options, dict):
        return values
    for options in raw_options.values():
        if not isinstance(options, list):
            continue
        for item in options:
            value = item
            if isinstance(item, dict):
                value = item.get('value') or item.get('name') or item.get('label')
            if value:
                values.add(str(value).strip().lower())
    return values


def check_option_alignment(connected):
    """Check whether each requested option value appears on its reference product."""
    checks = []
    for asin, requested, customization in connected[
        ['asin', 'options', 'customization_options']
    ].itertuples(index=False, name=None):
        if not isinstance(requested, list) or not requested:
            continue
        available = _listed_option_values(customization)
        requested_values = [option.split(':', 1)[-1].strip().lower() for option in requested]
        checks.append({
            'asin': asin,
            'requested_options': requested,
            'all_present_on_product': all(value in available for value in requested_values),
        })
    return pd.DataFrame(checks, columns=['asin', 'requested_options', 'all_present_on_product'])


class WebShopEnv:
    """Observable WebShop-style state machine over the 1,000-product catalog.

    States: home -> results -> item -> done.
    Targets (`target_id`, `target_attributes`, `required_options`) stay hidden
    from observations and are only evaluated on `click[Buy Now]`.
    """

    def __init__(self, products, results_limit=5):
        self.products = {p['id']: p for p in products}
        self.results_limit = results_limit
        self.done = True
        self._build_search_index(products)

    def _build_search_index(self, products):
        n_docs = max(len(products), 1)
        doc_freq = Counter()
        self._doc_tokens = {}
        self._title_tokens = {}
        for p in products:
            t_tokens = set(words(p['title']))
            d_tokens = set(words(f"{p['title']} {p['category']} {p['product_category']} {p['description']}"))
            self._title_tokens[p['id']] = t_tokens
            self._doc_tokens[p['id']] = d_tokens
            doc_freq.update(d_tokens)
        self._idf = {tok: math.log((n_docs + 1) / (df + 1)) + 1.0 for tok, df in doc_freq.items()}

    def _search_rank(self, query):
        q_tokens = [t for t in words(query) if t not in _SEARCH_STOP] or words(query)
        if not q_tokens:
            return []
        q_set = set(q_tokens)
        phrase = ' '.join(q_tokens)
        scored = []
        for pid, d_tokens in self._doc_tokens.items():
            overlap = q_set & d_tokens
            if not overlap:
                continue
            title_hits = q_set & self._title_tokens[pid]
            score = sum(self._idf.get(t, 1.0) for t in overlap)
            score += 1.5 * sum(self._idf.get(t, 1.0) for t in title_hits)
            if phrase and phrase in self.products[pid]['title'].lower():
                score += 3.0
            scored.append((-score, pid))
        scored.sort()
        return [pid for _, pid in scored[:self.results_limit]]

    def reset(self, goal):
        self.goal = goal
        self.page, self.current, self.results = 'home', None, []
        self.selected, self.history = {}, []
        self.done, self.steps, self.invalid = False, 0, 0
        return f"Shopping home. Instruction: {goal['instruction']}\nAvailable: search[query]"

    def observation(self, show_full_desc=False):
        if self.page == 'home':
            return 'Shopping home. Available: search[query]'
        if self.page == 'results':
            lines = ['Search results. Click a bracketed product ID:']
            for pid in self.results:
                p = self.products[pid]
                lines.append(f"[{pid}] {p['title'][:110]} | {p['price_text']} ({p['category']})")
            lines.append('[Back to Search]')
            return '\n'.join(lines)
        if self.page == 'item':
            p = self.products[self.current]
            desc = p['description'] if show_full_desc else (p['description'][:320] + ('...' if len(p['description']) > 320 else ''))
            opt_lines = [
                f"{name}: " + ' '.join(f'[{val}]' for val in vals)
                for name, vals in p['options'].items()
            ]
            opts_block = '\n'.join(opt_lines) if opt_lines else 'Options: none'
            return (
                f"Item [{p['id']}] {p['title']} | {p['price_text']} | Category: {p['category']}\n"
                f"Description: {desc or 'No description provided.'}\n"
                f"{opts_block}\n"
                f"Selected: {self.selected}\n"
                "[Description] [Buy Now] [Back to Results] [Back to Search]"
            )
        return 'Episode completed.'

    def _score_purchase(self, product):
        haystack = ' '.join([
            product['title'],
            product['description'],
            product['category'],
            product['product_category'],
            ' '.join(product['attributes']),
        ]).lower()
        hay_words = set(words(haystack))

        target_attrs = self.goal.get('target_attributes') or []
        attr_hits = 0
        for attr in target_attrs:
            attr_l = attr.lower()
            attr_toks = set(words(attr_l))
            if attr_l in haystack or (attr_toks and attr_toks <= hay_words):
                attr_hits += 1

        req_opts = self.goal.get('required_options') or {}
        opt_hits = sum(
            1 for k, v in req_opts.items()
            if str(self.selected.get(k, '')).casefold() == str(v).casefold()
        )
        option_score = (opt_hits / len(req_opts)) if req_opts else 1.0

        price_limit = self.goal.get('price_limit')
        has_price_req = price_limit is not None
        price_ok = (product['price'] is not None and product['price'] <= price_limit) if has_price_req else True

        total_criteria = len(target_attrs) + len(req_opts) + (1 if has_price_req else 0)
        matched_criteria = attr_hits + opt_hits + (1 if (has_price_req and price_ok) else 0)
        reward = (matched_criteria / total_criteria) if total_criteria > 0 else float(product['id'] == self.goal['target_id'])
        if has_price_req and not price_ok:
            reward *= 0.5
        exact_match = float(product['id'] == self.goal['target_id'] and option_score == 1.0)
        return round(reward, 4), exact_match

    def step(self, action):
        if self.done:
            raise RuntimeError('Episode ended. Call reset before another task.')
        self.steps += 1
        match = re.fullmatch(r'\s*(search|click)\[(.*?)\]\s*', str(action), flags=re.I | re.S)
        reward, exact_match, done, valid = 0.0, 0.0, False, True
        if not match:
            message, valid = 'Invalid syntax. Use search[...] or click[...].', False
        else:
            verb, label = match.group(1).lower(), match.group(2).strip()
            label_l = label.lower()
            if verb == 'search':
                if self.page not in {'home', 'results'}:
                    message, valid = 'Search unavailable on item page. Click Back to Results or Back to Search first.', False
                else:
                    self.results = self._search_rank(label)
                    self.page = 'results'
                    message = self.observation() if self.results else 'No matching products. Try a broader or different search.'
            elif label_l == 'back to search' and self.page in {'results', 'item'}:
                self.page, self.current, self.results, self.selected = 'home', None, [], {}
                message = self.observation()
            elif label_l == 'back to results' and self.page == 'item' and self.results:
                self.page, self.current, self.selected = 'results', None, {}
                message = self.observation()
            elif self.page == 'results':
                matched_pid = next((pid for pid in self.results if pid.casefold() == label.casefold()), None)
                if matched_pid:
                    self.page, self.current, self.selected = 'item', matched_pid, {}
                    message = self.observation()
                else:
                    message, valid = 'Product ID not in current search results.', False
            elif self.page == 'item' and label_l == 'description':
                message = self.observation(show_full_desc=True)
            elif self.page == 'item' and label_l == 'buy now':
                product = self.products[self.current]
                reward, exact_match = self._score_purchase(product)
                self.done, self.page, done = True, 'done', True
                message = (
                    f"Purchase simulated; episode finished. "
                    f"WebShop Reward: {reward:.2f} | Exact Target Match: {exact_match:.1f}"
                )
            elif self.page == 'item':
                product = self.products[self.current]
                option = next(
                    ((k, v) for k, vals in product['options'].items() for v in vals
                     if v.casefold() == label.casefold()),
                    None,
                )
                if option:
                    self.selected[option[0]] = option[1]
                    message = f"Selected {option[0]}: {option[1]}\n{self.observation()}"
                else:
                    message, valid = 'Not a clickable option on this item page.', False
            else:
                message, valid = 'Action not allowed in current state.', False
        if not valid:
            self.invalid += 1
        self.history.append({
            'step': self.steps,
            'action': action,
            'observation': message,
            'valid': valid,
            'reward': reward,
            'exact_match': exact_match,
        })
        return message, reward, done, {'valid': valid, 'page': self.page, 'exact_match': exact_match}


def query_from_instruction(instruction):
    """Strip conversational stop-words from an instruction to form a search query."""
    cleaned = _PRICE_LIMIT_RE.sub('', str(instruction or ''))
    return ' '.join(tok for tok in words(cleaned) if tok not in _SEARCH_STOP)


def _episode_summary(env, method, goal, status, trace, seconds=0.0, tokens=None):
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
        'purchased_id': env.current,
        'target_id': goal['target_id'],
        'selection': dict(env.selected),
        'latency_s': seconds,
        'tokens': tokens,
        'trace': trace,
    }


def parse_thought_and_action(raw):
    """Extract optional `Thought:` line and `Action: search[...]|click[...]` from LLM output."""
    text = str(raw or '')
    thought_m = _THOUGHT_RE.search(text)
    action_m = _ACTION_RE.search(text)
    thought = thought_m.group(1).strip() if thought_m else None
    action = f'{action_m.group(1).lower()}[{action_m.group(2).strip()}]' if action_m else None
    return thought, action


def _key_from_dotenv(names):
    """Look up a provider key near the notebook and kernel without exporting secrets."""
    notebook_dir = Path(__file__).resolve().parent
    cwd = Path.cwd()
    folders = dict.fromkeys((notebook_dir, *notebook_dir.parents[:3], cwd, *cwd.parents[:3]))
    for base in folders:
        env_path = base / '.env'
        if not env_path.is_file():
            continue
        values = {}
        for line in env_path.read_text(encoding='utf-8-sig').splitlines():
            assignment = line.strip().removeprefix('export ')
            name, separator, value = assignment.partition('=')
            if separator and name.strip() in names:
                values[name.strip()] = value.strip().strip('"').strip("'").strip()
        for name in names:
            if values.get(name):
                return values[name]
    return None


def _api_key(provider):
    names = {
        'groq': ('GROQ_API_KEY',),
        'openai': ('OPENAI_API_KEY', 'OPENAI__API_KEY'),
        'gemini': ('GEMINI_API_KEY',),
    }.get(provider)
    if names is None:
        raise ValueError("Set MODEL_PROVIDER to 'groq', 'openai', or 'gemini'.")
    for name in names:
        key = os.getenv(name, '').strip()
        if key:
            return key
    key = _key_from_dotenv(names)
    if key:
        return key
    for name in names:
        try:
            from google.colab import userdata
            key = userdata.get(name)
        except Exception:
            continue
        if key:
            return key
    raise RuntimeError(f"Provide {' or '.join(names)} via .env, environment variables, or Colab Secrets.")


def build_client(provider='groq'):
    """Construct a chat client for Groq, OpenAI, or Gemini."""
    from openai import OpenAI

    key = _api_key(provider)
    base_url = {
        'groq': 'https://api.groq.com/openai/v1',
        'gemini': 'https://generativelanguage.googleapis.com/v1beta/openai/',
    }.get(provider)
    return OpenAI(api_key=key, base_url=base_url, timeout=45.0)


def ask_model(client, system, prompt, cfg):
    start, last_error = time.perf_counter(), None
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
            text = (response.choices[0].message.content or '').strip()
            return text, used, time.perf_counter() - start
        except Exception as error:
            last_error = error
            if attempt < 2:
                time.sleep(2 ** attempt)
    raise RuntimeError(f'Hosted-model request failed after retries: {last_error}')


_REACT_EXAMPLE = (
    'Example:\n'
    'Instruction: i need a black wireless mouse under $30\n'
    'Observation: Shopping home. Available: search[query]\n'
    'Thought: Search for wireless black mouse.\n'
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
    'Thought: Select the requested black color option before purchasing.\n'
    'Action: click[black]\n'
    'Observation: Selected color: black ...\n'
    'Thought: Product is wireless, under $30, and black is selected. Buy now.\n'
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
    'ReAct': 'Before Action, write one concise "Thought:" line reasoning about the instruction and latest observation.',
    'Reason-only': (
        'Choose a product and its options to satisfy the shopping request. '
        'Use only the candidates shown. Return a JSON object with an asin string '
        'and an options object mapping option names to listed values. Use {} for no options.'
    ),
}


def agent_prompt_instructions(mode):
    """Return the policy-specific instruction included in the actual model prompt."""
    if mode not in _AGENT_INSTRUCTIONS:
        raise ValueError(f'Unknown method: {mode}')
    return _AGENT_INSTRUCTIONS[mode]


def _agent_system(mode):
    instructions = agent_prompt_instructions(mode)
    if mode == 'Reason-only':
        return instructions
    example = _REACT_EXAMPLE if mode == 'ReAct' else _ACT_EXAMPLE
    return '\n\n'.join((_SHOPPING_RULES, instructions, example))


def _interactive_history(goal, observation):
    return f"Instruction: {goal['instruction']}\nObservation: {observation}"


def _reason_candidate_prompt(goal, env):
    candidates = [
        {
            'asin': item['id'], 'title': item['title'], 'price': item['price_text'],
            'description': item['description'][:320], 'options': item['options'],
        }
        for item in (env.products[asin] for asin in env.results)
    ]
    return json.dumps({'instruction': goal['instruction'], 'candidates': candidates}, ensure_ascii=False)


def format_agent_prompt(mode, goal, products, cfg):
    """Show the system prompt and first user message for a local example, without an API call."""
    system = _agent_system(mode)
    env = WebShopEnv(products, results_limit=cfg['results_limit'])
    observation = env.reset(goal)
    if mode == 'Reason-only':
        query = query_from_instruction(goal['instruction'])
        env.step(f'search[{query}]')
        user = _reason_candidate_prompt(goal, env) if env.results else 'No model call: the search found no listings.'
    else:
        user = _interactive_history(goal, observation) + '\nNext step:'
    return f'SYSTEM PROMPT\n{system}\n\nFIRST USER MESSAGE\n{user}'


def reason_only_episode(goal, client, cfg, products):
    """Make one model choice from a fixed set of search results, with no feedback loop."""
    method = 'Reason-only'
    env = WebShopEnv(products, results_limit=cfg['results_limit'])
    env.reset(goal)
    query = query_from_instruction(goal['instruction'])
    env.step(f'search[{query}]')
    if not env.results:
        return _episode_summary(env, method, goal, 'no_results', env.history)

    system = _agent_system(method)
    prompt = _reason_candidate_prompt(goal, env)
    response, tokens, seconds = ask_model(client, system, prompt, cfg)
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


def model_episode(goal, mode, client, cfg, products):
    """Run one live-model episode on `WebShopEnv`."""
    if mode == 'Reason-only':
        return reason_only_episode(goal, client, cfg, products)

    env = WebShopEnv(products, results_limit=cfg['results_limit'])
    observation = env.reset(goal)
    history = _interactive_history(goal, observation)
    total_tokens, usage_seen, seconds, status = 0, True, 0.0, 'step_limit'
    trace = []
    system_prompt = _agent_system(mode)
    for step in range(1, cfg['max_steps'] + 1):
        raw, used, latency = ask_model(client, system_prompt, history + '\nNext step:', cfg)
        seconds += latency
        if used is None:
            usage_seen = False
        else:
            total_tokens += used
        thought, action = parse_thought_and_action(raw)
        if action:
            obs, _, done, info = env.step(action)
            valid = info['valid']
        else:
            obs = 'Invalid format. Output one line starting with Action: search[...] or Action: click[...].'
            done, valid = False, False
            env.invalid += 1
            env.steps += 1
        obs = obs[:cfg['observation_chars']]
        trace.append({
            'step': step,
            'thought': thought,
            'model_output': raw,
            'action': action,
            'observation': obs,
            'valid': valid,
        })
        history += f'\n{raw}\nObservation: {obs}'
        if done:
            status = 'finished'
            break
    return _episode_summary(
        env, mode, goal, status, trace,
        seconds=seconds, tokens=total_tokens if usage_seen else None,
    )


def run_model_policies(goals, products, methods, client, cfg, *, task_set=None):
    """Evaluate hosted-LLM policies (e.g. ['Act', 'ReAct']) on the same `goals`."""
    goals = list(goals)
    total = len(goals)
    prefix = f'{task_set} | ' if task_set else ''
    rows = []
    for index, goal in enumerate(goals, start=1):
        for method in methods:
            label = 'Act-only' if method == 'Act' else method
            print(f"{prefix}{label} | Starting {index}/{total} ({goal['id']})", flush=True)
            try:
                rows.append(model_episode(goal, method, client, cfg, products))
            except Exception as error:
                print('  MODEL ERROR:', error, flush=True)
                rows.append({
                    'id': goal['id'],
                    'instruction': goal['instruction'],
                    'method': method,
                    'status': 'api_error',
                    'error': str(error),
                    'reward': None,
                    'exact_match': None,
                })
    if rows:
        errors = sum(row['status'] == 'api_error' for row in rows)
        print(f'{prefix}Finished {len(rows)} episode attempts. API errors: {errors}.', flush=True)
    return pd.DataFrame(rows)


def summarize(results):
    """Aggregate accuracy, WebShop reward, steps, invalid actions, tokens, and latency."""
    valid = results[results['status'] != 'api_error']
    return valid.groupby('method', as_index=False, sort=False).agg(
        n=('reward', 'count'),
        exact_match_rate=('exact_match', 'mean'),
        avg_webshop_reward=('reward', 'mean'),
        avg_steps=('steps', 'mean'),
        avg_invalid_actions=('invalid_actions', 'mean'),
        avg_tokens=('tokens', 'mean'),
        avg_latency_s=('latency_s', 'mean'),
    )


def run_webshop_comparison(task_sets, products, methods, client, cfg):
    """Return individual episodes and per-split scores for the same agent methods."""
    results = pd.concat([
        run_model_policies(goals, products, methods, client, cfg, task_set=label).assign(task_set=label)
        for label, goals in task_sets.items()
    ], ignore_index=True)
    attempts = results.assign(api_error=results['status'].eq('api_error'))
    coverage = attempts.groupby(['task_set', 'method'], sort=False).agg(
        episodes=('id', 'size'), api_errors=('api_error', 'sum'),
    ).reset_index()
    scored = results.loc[~attempts['api_error']]
    if scored.empty:
        return results, coverage

    scores = pd.concat([
        summarize(group).assign(task_set=label)
        for label, group in scored.groupby('task_set', sort=False)
    ], ignore_index=True)
    return results, coverage.merge(scores, on=['task_set', 'method'], how='left')


def run_hosted_webshop_comparison(task_sets, products, methods, provider, cfg):
    """Validate the model choice and run the supplied task sets with the selected provider."""
    if not cfg['model'].strip():
        raise ValueError('Set MODEL_NAME in the experiment settings cell.')
    client = build_client(provider)
    return run_webshop_comparison(task_sets, products, methods, client, cfg)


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


def save_results(results, folder='react_webshop_results'):
    """Persist per-episode metrics (`scores.csv`) and full traces (`trajectories.jsonl`)."""
    output = Path(folder)
    output.mkdir(exist_ok=True, parents=True)
    results.drop(columns=['trace'], errors='ignore').to_csv(output / 'scores.csv', index=False)
    with (output / 'trajectories.jsonl').open('w', encoding='utf8') as stream:
        for item in results.to_dict('records'):
            stream.write(json.dumps(item, default=str, ensure_ascii=False) + '\n')
    return output
