"""Shop and check a proposed purchase using only public request and listing data."""
import re

from .webshopenv import WebShopEnv, query_from_instruction

CHECKOUT_RULES_VERSION = 'explicit-options-and-budget-v1'
_AMOUNT = r'\d+(?:,\d{3})*(?:\.\d+)?'
_BUDGET = re.compile(
    rf'\b(?:with a )?maximum price of\s*\$?\s*({_AMOUNT})|'
    rf'(?:\b(?:up to|no more than|less than|under|below|cheaper than|lower than|at most)|<=)\s*'
    rf'(?:\$\s*({_AMOUNT})|({_AMOUNT})\s*(?:USD|dollars)\b)', re.I,
)
_PLAIN_SIZE = re.compile(r'\bsize\s+(\d+(?:\.\d+)?|(?:xxs|xs|s|m|l|xl|xxl|xxxl))\b', re.I)


class CheckoutRules:
    """Read explicit option labels, simple sizes, and budget phrases from the request."""

    def __init__(self, instruction, option_names):
        price = _BUDGET.search(instruction)
        self.budget = float(next(value for value in price.groups() if value).replace(',', '')) if price else None
        labels = '|'.join(re.escape(name) for name in sorted(option_names, key=lambda name: (-len(name), name)))
        instruction = _BUDGET.sub('', instruction)
        fields = list(re.finditer(rf'(?<![\w-])({labels})\s*:\s*', instruction, re.I)) if labels else []
        self.options = {}
        for index, field in enumerate(fields):
            end = fields[index + 1].start() if index + 1 < len(fields) else len(instruction)
            value = instruction[field.end():end].strip(' ,.;')
            if value:
                self.options[field[1].casefold()] = value
        if 'size' not in self.options and (size := _PLAIN_SIZE.search(instruction)):
            self.options['size'] = size[1]

    def available_choices(self, listing):
        """Resolve recognized option requests to the actual clickable values on an open listing."""
        return {
            name: next((value for value in listing['options'].get(name, ())
                        if value.casefold() == requested.casefold()), None)
            for name, requested in self.options.items()
        }

    def issues(self, listing, selected):
        """Explain missing options, incorrect selections, and unverifiable or excessive prices."""
        problems = []
        if self.budget is not None:
            price = listing['price']
            if price is None:
                problems.append(f'the listing has no confirmed price for the ${self.budget:g} budget')
            elif price > self.budget:
                problems.append(f'the listing price ${price:g} exceeds the ${self.budget:g} budget')
        for name, value in self.available_choices(listing).items():
            if value is None:
                problems.append(f'{name} {self.options[name]} is unavailable on this listing')
            elif selected.get(name) != value:
                problems.append(f'select the requested {name} {value}')
        return problems


class CheckoutCheckedEnv(WebShopEnv):
    """Add a pre-checkout check while keeping search, navigation, and the scorer shared."""

    def reset(self, goal):
        """Build the check from the visible text and catalog option names."""
        option_names = {name for listing in self.products.values() for name in listing['options']}
        self.rules = CheckoutRules(goal['instruction'], option_names)
        return super().reset(goal)

    def step(self, action):
        """Return feedback for a blocked checkout and charge one turn for the attempted action."""
        if self.page == 'item' and action.strip().casefold() == 'click[buy now]':
            problems = self.rules.issues(self.products[self.current], self.selected)
            if problems:
                self.steps += 1
                message = 'Checkout check blocked this purchase. ' + '. '.join(problems) + '.\n' + self.observation()
                self.history.append({
                    'step': self.steps, 'action': action, 'observation': message, 'valid': True,
                    'reward': 0.0, 'exact_match': 0.0, 'checkout_blocked': True,
                })
                return message, 0.0, False, {'valid': True, 'page': self.page, 'checkout_blocked': True}
        return super().step(action)


def shop_with_rules(store, instruction, max_steps):
    """Search once and inspect listings in rank order until one passes the known checks."""
    query = query_from_instruction(instruction, normalize='normalization' in store.search_features)
    store.step(f'search[{query}]')
    for listing_id in store.results:
        # Reserve one action to open the item and one to check out.
        if store.steps + 2 > max_steps:
            break
        if store.page == 'item':
            if store.steps + 3 > max_steps:
                break
            store.step('click[Back to Results]')
        store.step(f'click[{listing_id}]')
        listing = store.products[listing_id]
        choices = store.rules.available_choices(listing)
        if store.rules.issues(listing, choices) or store.steps + len(choices) + 1 > max_steps:
            continue
        # WebShop uses option values as click labels, so check the actual selection at checkout.
        for value in choices.values():
            store.step(f'click[{value}]')
        store.step('click[Buy Now]')
        if store.done:
            return 'finished'
    return 'step_limit' if store.steps == max_steps else 'no_checked_purchase'
