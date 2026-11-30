"""Local WebShop simulator, search, and purchase scoring."""
from __future__ import annotations

from collections import Counter
import math
import re


# Recognize budget phrases such as "under $50" in a shopping request.
_PRICE_LIMIT_RE = re.compile(
    r'(?:less than|under|below|cheaper than|lower than|at most|<=)\s*\$?\s*(\d+(?:\.\d+)?)',
    flags=re.I,
)
# Ignore common conversational words when building or ranking queries.
_SEARCH_STOP = set(
    'a an the i m s t re ve ll d me my we you with for in on of to and or buy find get need look '
    'looking want would like product item something that is are be under below less than price'.split()
)


def words(text):
    """Lowercase alphanumeric tokenization."""
    return re.findall(r'[a-z0-9]+', str(text).lower())


def extract_price_limit(instruction):
    """Extract an explicit upper price constraint from a shopping instruction, if any."""
    match = _PRICE_LIMIT_RE.search(str(instruction or ''))
    return float(match.group(1)) if match else None


class WebShopEnv:
    """Simulate a shopping session over a catalog of product records.

    A session starts at home. Shoppers can move between search results and
    listings until checkout. The simulator keeps the answer key private and
    evaluates the purchase when the shopper selects `click[Buy Now]`.
    """

    def __init__(self, products, results_limit=5):
        """Store products by ID and build the search index for this catalog."""
        self.products = {p['id']: p for p in products}
        self.results_limit = results_limit
        # A shopper must start a request with reset() before taking an action.
        self.done = True
        self._build_search_index(products)

    def _build_search_index(self, products):
        """Record searchable words and give rarer words higher weights."""
        n_docs = max(len(products), 1)
        doc_freq = Counter()
        self._doc_tokens = {}
        self._title_tokens = {}
        for p in products:
            # Keep title words separate so the ranker can give them extra weight.
            t_tokens = set(words(p['title']))
            d_tokens = set(words(f"{p['title']} {p['category']} {p['product_category']} {p['description']}"))
            self._title_tokens[p['id']] = t_tokens
            self._doc_tokens[p['id']] = d_tokens
            doc_freq.update(d_tokens)
        self._idf = {tok: math.log((n_docs + 1) / (df + 1)) + 1.0 for tok, df in doc_freq.items()}

    def _search_rank(self, query):
        """Return the top product IDs by word overlap, favoring title matches."""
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
            # Negating the score puts the best matches first in an ascending sort.
            scored.append((-score, pid))
        scored.sort()
        return [pid for _, pid in scored[:self.results_limit]]

    def reset(self, goal):
        """Start a new request at the home page with an empty selection and history."""
        self.goal = goal
        self.page, self.current, self.results = 'home', None, []
        self.selected, self.history = {}, []
        self.done, self.steps, self.invalid = False, 0, 0
        return f"Shopping home. Instruction: {goal['instruction']}\nAvailable: search[query]"

    def observation(self, show_full_desc=False):
        """Describe the current page, including the listings or actions visible there."""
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
            # Keep the default item view short. The Description action shows the full text.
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
        """Return partial reward and exact match using the request's scoring criteria."""
        # Match requested attributes against the listing text and product metadata.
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
        # A missing or above-budget price reduces the reward for a budgeted request.
        if has_price_req and not price_ok:
            reward *= 0.5
        # Exact match checks the reference product and required options.
        exact_match = float(product['id'] == self.goal['target_id'] and option_score == 1.0)
        return round(reward, 4), exact_match

    def step(self, action):
        """Run one action and return the observation, reward, done flag, and action details."""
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
                # search[query] ranks catalog listings from the home or results page.
                if self.page not in {'home', 'results'}:
                    message, valid = 'Search unavailable on item page. Click Back to Results or Back to Search first.', False
                else:
                    self.results = self._search_rank(label)
                    self.page = 'results'
                    message = self.observation() if self.results else 'No matching products. Try a broader or different search.'
            elif label_l == 'back to search' and self.page in {'results', 'item'}:
                # Back to Search clears the previous results and any selections.
                self.page, self.current, self.results, self.selected = 'home', None, [], {}
                message = self.observation()
            elif label_l == 'back to results' and self.page == 'item' and self.results:
                # Back to Results keeps the previous listings and clears the open item.
                self.page, self.current, self.selected = 'results', None, {}
                message = self.observation()
            elif self.page == 'results':
                # click[PRODUCT_ID] opens a listing from the current results.
                matched_pid = next((pid for pid in self.results if pid.casefold() == label.casefold()), None)
                if matched_pid:
                    self.page, self.current, self.selected = 'item', matched_pid, {}
                    message = self.observation()
                else:
                    message, valid = 'Product ID not in current search results.', False
            elif self.page == 'item' and label_l == 'description':
                # Description shows the full text while leaving the listing open.
                message = self.observation(show_full_desc=True)
            elif self.page == 'item' and label_l == 'buy now':
                # Buy Now scores the current product and ends the session.
                product = self.products[self.current]
                reward, exact_match = self._score_purchase(product)
                self.done, self.page, done = True, 'done', True
                message = (
                    f"Purchase simulated; episode finished. "
                    f"WebShop Reward: {reward:.2f} | Exact Target Match: {exact_match:.1f}"
                )
            elif self.page == 'item':
                # An option click sets or replaces the choice for its group, such as color.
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
        # Keep accepted and rejected actions in the trace for inspection and evaluation.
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
    """Turn a shopping request into a query by removing budget phrases and filler words."""
    cleaned = _PRICE_LIMIT_RE.sub('', str(instruction or ''))
    return ' '.join(tok for tok in words(cleaned) if tok not in _SEARCH_STOP)
