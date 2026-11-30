"""Independent counterexamples and controls for WebShop scoring and retrieval."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03_react'))

from webshop_helpers import helpers, webshop_results
from webshop_helpers.webshop_audit import episode_metrics, feasibility_rows, full_reward_alternatives, retrieval_rows
from webshop_helpers.webshopenv import WebShopEnv, query_from_instruction

import pandas as pd


class WebShopAuditTests(unittest.TestCase):
    """Check outcomes through simulator actions using independently specified scores."""

    def setUp(self):
        self.listing = {
            'id': 'reference', 'title': 'Test T-shirt', 'description': '',
            'category': 'fashion', 'product_category': 'short sleeves',
            'attributes': ['cotton', 'machine washable'], 'price': 30.0, 'price_text': '$30',
            'options': {'color': ['Red', 'Blue'], 'size': ['Small', 'Large']},
        }
        self.goal = {
            'id': 'test', 'source': 'synthetic', 'instruction': 'Buy a red small cotton T-shirt',
            'target_id': 'reference', 'target_attributes': ['cotton'], 'price_limit': 30.0,
            'required_options': {'color': 'Red', 'size': 'Small'},
        }

    def purchase(self, listing, goal, choices=('Red', 'Small')):
        """Find the fixture through ordinary search and apply the explicit option clicks."""
        env = WebShopEnv([listing])
        env.reset(goal)
        self.assertTrue(env.step('search[Test]')[3]['valid'])
        self.assertTrue(env.step(f"click[{listing['id']}]")[3]['valid'])
        for choice in choices:
            self.assertTrue(env.step(f'click[{choice}]')[3]['valid'])
        _, reward, done, info = env.step('click[Buy Now]')
        self.assertTrue(done)
        return reward, info['exact_match']

    def test_negation_substrings_contradictions_and_multiword_evidence(self):
        """Negation or scattered and substring matches must never get attribute credit."""
        cases = [
            ('waterproof', 'This jacket is not waterproof.', [], 0.0),
            ('waterproof', 'It is not very waterproof.', ['waterproof'], 0.0),
            ('waterproof', "This jacket isn't waterproof.", [], 0.0),
            ('waterproof', 'Waterproof: no.', ['waterproof'], 0.0),
            ('waterproof', 'Waterproofing spray sold separately.', [], 0.0),
            ('red', 'Includes one hundred pieces.', [], 0.0),
            ('cotton', 'Cotton-free polyester fabric.', [], 0.0),
            ('machine washable', 'The machine dries fabric. These are hand washable.', [], 0.0),
            ('machine washable', 'Machine-washable fabric.', [], 1.0),
            ('twin size', 'Center Support Legs (Twin Size): No', ['twin size'], 1.0),
        ]
        for attr, description, metadata, reward in cases:
            with self.subTest(description=description):
                listing = {**self.listing, 'description': description, 'attributes': metadata, 'id': 'different'}
                goal = {**self.goal, 'target_attributes': [attr], 'required_options': {}, 'price_limit': None}
                self.assertEqual(self.purchase(listing, goal, ()), (reward, 0.0))

    def test_common_attribute_wording_matches_without_erasing_negation(self):
        """Accept specific equivalences while preserving stronger claims and negation."""
        examples = [
            ('machine washable', 'This can be washed in a washing machine.', 1.0),
            ('machine wash', 'Machine-washable fabric.', 1.0),
            ('dishwasher-safe', 'Safe for the dishwasher.', 1.0),
            ('short sleeve', 'A short-sleeved top.', 1.0),
            ('pocket', 'Includes two side pockets.', 1.0),
            ('pockets', 'A top without pockets.', 0.0),
            ('pockets', 'A pocket-sized tracker.', 0.0),
            ('rechargeable', 'The battery can be recharged.', 1.0),
            ('waterproof', 'Durable water-proof fabric.', 1.0),
            ('waterproof', 'Water resistance: excellent.', 0.0),
            ('water resistant', 'Water resistance is rated for light spray.', 1.0),
            ('waterproof', 'Water-proof: no.', 0.0),
            ('machine washable', "This can't be machine washed.", 0.0),
            ('machine washable', 'Hand wash only.', 0.0),
        ]
        for attr, description, expected in examples:
            with self.subTest(description=description):
                listing = {**self.listing, 'description': description, 'attributes': [], 'id': 'different'}
                goal = {**self.goal, 'target_attributes': [attr], 'required_options': {}, 'price_limit': None}
                self.assertEqual(self.purchase(listing, goal, ()), (expected, 0.0))

    def test_budget_penalty_applies_after_the_optional_price_criterion(self):
        """Below/equal price qualifies. Over-budget and unknown price halve partial credit."""
        for price, expected in ((29.99, 1.0), (30.0, 1.0), (30.01, 0.375), (None, 0.375)):
            with self.subTest(price=price):
                self.assertEqual(self.purchase({**self.listing, 'price': price}, self.goal), (expected, 1.0))
        self.assertEqual(
            self.purchase({**self.listing, 'price': None}, {**self.goal, 'price_limit': None}),
            (1.0, 1.0),
        )

    def test_reward_constraints_and_valid_alternatives(self):
        """Check material, exact color/size, missing choices, and inclusive price limits."""
        cases = [
            ({}, ('Red', 'Small'), (1.0, 1.0)),
            ({'id': 'alternative'}, ('Red', 'Small'), (1.0, 0.0)),
            ({'attributes': ['polyester']}, ('Red', 'Small'), (0.75, 1.0)),
            ({}, ('Blue', 'Small'), (0.75, 0.0)),
            ({}, ('Red', 'Large'), (0.75, 0.0)),
            ({}, ('Red',), (0.75, 0.0)),
            ({}, (), (0.5, 0.0)),
            ({'price': 29.99}, ('Red', 'Small'), (1.0, 1.0)),
            ({'price': 30.01}, ('Red', 'Small'), (0.375, 1.0)),
            ({'price': None}, ('Red', 'Small'), (0.375, 1.0)),
        ]
        for changes, choices, expected in cases:
            with self.subTest(changes=changes, choices=choices):
                self.assertEqual(self.purchase({**self.listing, **changes}, self.goal, choices), expected)

    def test_step_limit_while_item_open_has_no_purchase_or_credit(self):
        """A valid inspection cannot count as a completed sale."""
        config = {**webshop_results.CONFIG, 'max_steps': 2}
        replies = [('Action: search[Test]', 3, 0), ('Action: click[reference]', 4, 0)]
        with patch.object(helpers, 'ask_model', side_effect=replies):
            row = helpers.model_episode(self.goal, 'ReAct', None, config, [self.listing])
        self.assertEqual((row['status'], row['reward'], row['purchased_id']), ('step_limit', 0, None))
        self.assertEqual(row['trace'][0]['result_ids'], ['reference'])

    def test_search_changes_can_be_enabled_independently(self):
        """Test compound handling, structured attributes, and metadata-only option values."""
        searches = [
            ('normalization', 'tshirt'),
            ('attributes', 'cotton'),
            ('options', 'Blue'),
        ]
        for feature, query in searches:
            with self.subTest(feature=feature):
                for enabled in (False, True):
                    env = WebShopEnv([self.listing], search_features=(feature,) if enabled else ())
                    env.reset(self.goal)
                    env.step(f'search[{query}]')
                    self.assertEqual(env.results, ['reference'] if enabled else [])
        self.assertEqual(query_from_instruction('T-shirt with a maximum price of $50', normalize=True), 'tshirt')
        self.assertEqual(query_from_instruction('t shirt', normalize=True), 'tshirt')

    def test_result_limits_measure_real_visible_pages(self):
        """Each limit exposes only its prefix, while oracle and request queries stay distinct."""
        catalog = [{**self.listing, 'id': f'{i:02d}', 'title': 'Test cotton T-shirt'} for i in range(21)]
        goal = {**self.goal, 'target_id': '06'}
        rows = retrieval_rows(catalog, [goal]).query("query == 'Request text'")
        self.assertEqual(rows['limit'].tolist(), [5, 10, 15, 20])
        self.assertEqual(rows['hit'].tolist(), [False, True, True, True])
        self.assertTrue(rows['observation_chars'].is_monotonic_increasing)
        self.assertEqual(rows['reference_checkout'].tolist(), [False, True, True, True])
        self.assertEqual(feasibility_rows(catalog, [goal]).iloc[0]['status'], 'full_reward')

    def test_audit_preserves_prompt_and_observation_on_disconnect(self):
        """A transport failure retains previous actions and the exact attempted prompt."""
        config = {**webshop_results.CONFIG, 'capture_prompts': True}
        replies = [('Action: search[Test]', 3, 0), helpers.ModelRequestError('Disconnected')]
        with patch.object(helpers, 'ask_model', side_effect=replies):
            row, _ = webshop_results._run_episode(self.goal, 'ReAct', None, config, [self.listing])
        self.assertEqual(row['status'], 'api_error')
        first, failed = row['trace']
        self.assertIn(first['observation'], failed['model_input']['user'])
        self.assertIn('Turns remaining, including this one: 11', failed['model_input']['user'])
        self.assertEqual(failed['model_error'], 'Disconnected')

    def test_catalog_alternative_probe_obeys_budget_and_options(self):
        """An alternative only qualifies when ordinary checkout satisfies every requirement."""
        offerings = [
            self.listing,
            {**self.listing, 'id': 'alternative'},
            {**self.listing, 'id': 'over-budget', 'price': 31},
            {**self.listing, 'id': 'wrong-color', 'options': {'color': ['Blue'], 'size': ['Small']}},
        ]
        self.assertEqual(full_reward_alternatives(offerings, self.goal), ['alternative'])

    def test_agent_prompts_use_public_listing_data_and_hide_the_answer_key(self):
        """All agents use the same configured retrieval and see no evaluator-only details."""
        goal = {**self.goal, 'instruction': 'Buy a blue shirt', 'target_id': 'private-ASIN',
                'target_attributes': ['private-attribute'],
                'required_options': {'color': 'private-answer'}}
        cfg = {**webshop_results.CONFIG, 'results_limit': 1, 'search_features': ('options',)}
        captured = {}
        for method in ('Reason-only', 'Act', 'ReAct'):
            prompt = helpers.format_agent_prompt(method, goal, [self.listing], cfg)
            self.assertNotIn('private-', prompt)
            captured[method] = prompt.split('FIRST USER MESSAGE\n', 1)[-1]
        self.assertIn('"asin": "reference"', captured['Reason-only'])
        self.assertEqual(captured['Act'], captured['ReAct'])

    def test_model_usage_records_prompt_and_completion_counts(self):
        """Keep server-reported input and output usage in the saved model exchange."""
        from types import SimpleNamespace

        usage = SimpleNamespace(prompt_tokens=10, completion_tokens=4, total_tokens=14)
        message = SimpleNamespace(content='Action: search[shirt]')
        response = SimpleNamespace(usage=usage, choices=[SimpleNamespace(message=message)])
        completions = SimpleNamespace(create=lambda **kwargs: response)
        client = SimpleNamespace(chat=SimpleNamespace(completions=completions))
        saved = {}
        reply, tokens, _ = helpers.ask_model(
            client, 'system', 'request', {**webshop_results.CONFIG, 'model': 'model'}, usage_record=saved,
        )
        self.assertEqual((reply, tokens), ('Action: search[shirt]', 14))
        self.assertEqual(saved, {'input_tokens': 10, 'output_tokens': 4})

    def test_live_summary_excludes_unscored_attempts_and_counts_searches(self):
        """Use observed results and reported token usage in controlled-run summaries."""
        rows = pd.DataFrame([
            {'method': 'ReAct', 'status': 'finished', 'reward': 1, 'steps': 3, 'tokens': 18,
             'target_id': 'b', 'trace': [{'action': 'search[a]', 'result_ids': ['b']},
                                        {'action': 'search[a]', 'result_ids': ['b']},
                                        {'action': 'click[Buy Now]'}]},
            {'method': 'ReAct', 'status': 'api_error', 'reward': None, 'trace': []},
        ])
        summary = episode_metrics(rows).iloc[0]
        self.assertEqual(summary['unscored'], 1)
        self.assertEqual(summary['target_retrieval_rate'], 1)
        self.assertAlmostEqual(summary['repeat_action_rate'], 1 / 3)
        self.assertEqual(summary['average_searches'], 2)
        self.assertEqual(summary['repeat_search_rate'], 0.5)
        self.assertEqual(summary['repeat_result_set_rate'], 0.5)
        self.assertEqual(summary['termination_counts'], {'finished': 1, 'api_error': 1})
        self.assertEqual(summary['mean_model_tokens'], 18)
