"""Verify WebShop scoring, protocol parsing, and checkpoint behavior offline."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import current_thread
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03_react'))
import helpers
from webshopenv import WebShopEnv
import webshop_results as results


class WebShopTests(unittest.TestCase):
    """Cover the pieces that connect stored tasks, model choices, and evaluation."""

    def test_option_audit_uses_explicit_shopper_options(self):
        """Product annotations can contain choices that the shopper did not request."""
        connected = pd.DataFrame([{
            'asin': 'nuts', 'options': ['Flavor: Pecan', 'Size: unavailable'],
            'instruction_options': ['  PECAN '], 'customization_options': {'flavor': 'Pecan'},
        }])
        checks = helpers.check_option_alignment(connected)
        self.assertEqual(checks.loc[0, 'requested_options'], ['  PECAN '])
        self.assertTrue(checks.loc[0, 'all_present_on_product'])

    def test_blank_requested_attributes_remain_blank(self):
        """General product metadata stays out of human task requirements."""
        goals = helpers.build_goals(
            [{'id': 'item', 'options': {}}],
            {'item': [{'instruction': 'Find a shirt', 'instruction_attributes': [],
                       'attributes': ['silk']}]},
            {'item': {'attributes': ['blue']}},
        )
        self.assertEqual(goals[0]['target_attributes'], [])

    def test_multiple_prices_and_listing_price(self):
        """An adjacent pair of dollar amounts counts as multiple prices."""
        products = pd.DataFrame([
            {'asin': 'one', 'pricing': '$1.01$1.74', 'full_description': '', 'customization_options': {}},
            {'asin': 'two', 'pricing': '$2.00', 'full_description': '', 'customization_options': {}},
        ])
        prices = products['pricing'].map(helpers.parse_price)
        metrics = helpers.summarize_catalog_quality(products, pd.DataFrame({'attributes': [[]]}), prices)
        counts = metrics.set_index('metric')['count']
        self.assertEqual(counts['Products with multiple dollar amounts'], 1)
        self.assertEqual(prices.tolist(), [1.01, 2.0])

    def test_reject_multiple_actions_and_keep_controls(self):
        """The model has one action per turn and still sees all checkout controls."""
        self.assertEqual(helpers.parse_thought_and_action('Thought: try\nAction: search[shirt]'),
                         ('try', 'search[shirt]'))
        self.assertIsNone(helpers.parse_thought_and_action('Action: search[shirt]\nAction: click[Buy Now]')[1])
        self.assertIsNone(helpers.parse_thought_and_action('Action: search[shirt]\nAction: skip')[1])
        controls = 'Color: [Blue] [Red]\n[Description] [Buy Now] [Back to Results]'
        obs = helpers.shorten_observation('Item\nDescription: ' + 'x' * 1000 + '\n' + controls, 100)
        self.assertLessEqual(len(obs), 100)
        self.assertTrue(obs.endswith(controls))

    def test_alternative_product_earns_full_reward(self):
        """Full local reward and exact reference match can disagree."""
        alternative = {
            'id': 'alternative', 'title': 'Blue shirt', 'category': 'clothing', 'product_category': 'tops',
            'description': 'cotton shirt', 'attributes': [], 'price': 9, 'price_text': '$9',
            'options': {'color': ['Blue']},
        }
        store = WebShopEnv([alternative])
        store.reset({'instruction': 'Blue shirt under $20', 'target_id': 'reference',
                     'target_attributes': ['shirt'], 'required_options': {'color': 'blue'}, 'price_limit': 20})
        for action in ['search[shirt]', 'click[alternative]', 'click[Blue]']:
            store.step(action)
        _, reward, done, details = store.step('click[Buy Now]')
        self.assertTrue(done)
        self.assertEqual((reward, details['exact_match']), (1, 0))
        summary = helpers.summarize(pd.DataFrame([
            dict(status='finished', method='Act', reward=reward, exact_match=0, steps=4,
                 invalid_actions=0, tokens=50, latency_s=1),
            dict(status='api_error', method='Act'),
        ]))
        self.assertEqual(summary.loc[0, 'n'], 1)
        self.assertEqual(summary.loc[0, 'full_reward_success_rate'], 1)

    def test_checkpoint_resumes_only_provider_errors(self):
        """A resume keeps scored episodes and replaces failed provider attempts."""
        task_sets = {'test': [{'id': 'test'}]}
        def episode(goal, method, client, config, catalog):
            status = 'api_error' if method == 'ReAct' else 'finished'
            return {'id': goal['id'], 'method': method, 'status': status, 'trace': []}, False

        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            manifest = {'methods': list(results.METHODS), 'task_ids': {'test': ['test']}}
            kwargs = dict(checkpoint=path / 'resume.sqlite', output=path, workers=2, minimum_interval=0)
            with patch.object(results, 'run_manifest', return_value=manifest), \
                    patch.object(helpers, 'build_client', return_value=MagicMock()), \
                    patch.object(results, '_run_episode', side_effect=episode):
                results.run_checkpointed(task_sets, [], **kwargs)
            with patch.object(results, 'run_manifest', return_value=manifest), \
                    patch.object(helpers, 'build_client', return_value=MagicMock()), \
                    patch.object(results, '_run_episode', return_value=(
                        {'id': 'test', 'method': 'ReAct', 'status': 'finished', 'trace': []}, False,
                    )) as attempt:
                results.run_checkpointed(task_sets, [], **kwargs)
                self.assertEqual(attempt.call_count, 1)
                self.assertEqual(attempt.call_args.args[1], 'ReAct')
            self.assertEqual(results.read_saved_episodes(path)['status'].tolist(), ['finished'] * 3)
            self.assertEqual(json.loads((path / 'manifest.json').read_text())['api_errors'], 0)

    def test_local_checkpoint_resumes_after_interrupt(self):
        """An interrupted notebook retries the in-flight request and retains prior scores."""
        tasks = {'Synthetic held-out': [{'id': name} for name in ('one', 'two')]}
        manifest = {'methods': list(results.METHODS), 'task_ids': {'Synthetic held-out': ['one', 'two']}}
        attempts = []
        kernel_thread = current_thread()

        config = results.local_model_config("https://huggingface.co/example/weights/resolve/main/model.gguf")

        def episode(goal, method, client, config, catalog):
            self.assertIs(current_thread(), kernel_thread)
            attempts.append(goal['id'])
            if attempts == ['one', 'two']:
                raise KeyboardInterrupt
            return {'id': goal['id'], 'method': method, 'status': 'finished'}, False

        with TemporaryDirectory() as directory, \
                patch.dict(os.environ, {'WEBSHOP_CHECKPOINT_DIR': directory}), \
                patch.object(results, 'run_manifest', return_value=manifest), \
                patch.object(results, '_run_episode', side_effect=episode):
            first = results.LocalWebShopModel.for_evaluation(tasks, config)
            options = dict(workers=1, methods=['ReAct'], provider='local', client_factory=MagicMock())
            with self.assertRaises(KeyboardInterrupt):
                results.run_checkpointed(tasks, [], checkpoint=first.run_dir / 'checkpoint.sqlite3',
                                         output=first.run_dir, **options)
            self.assertEqual(results.read_saved_episodes(first.run_dir)['id'].tolist(), ['one'])

            restarted = results.LocalWebShopModel.for_evaluation(tasks, config)
            self.assertEqual(restarted.run_dir, first.run_dir)
            self.assertEqual(restarted.run_dir.parent, Path(directory).resolve())
            results.run_checkpointed(tasks, [], checkpoint=restarted.run_dir / 'checkpoint.sqlite3',
                                     output=restarted.run_dir, **options)
            self.assertEqual(results.read_saved_episodes(restarted.run_dir)['id'].tolist(), ['one', 'two'])
            self.assertEqual(attempts, ['one', 'two', 'two'])

    def test_local_startup_timeout_allows_progress_but_bounds_stalls(self):
        """A progressing server gets more time while silent or exited servers report a clear error."""
        for label, log_updates, ready_after, exit_code, expected in (
            ('quiet', (), None, None, 'no new startup log output for 8 minutes'),
            ('progressing', (400,), 600, None, None),
            ('total timeout', (400, 800), None, None, 'still loading after 15 minutes'),
            ('exited', (), None, -9, 'exited with code -9'),
        ):
            with self.subTest(label=label), TemporaryDirectory() as directory:
                log = Path(directory) / 'server.log'
                log.write_text('loading weights\n', encoding='utf-8')
                process = MagicMock()
                process.poll.return_value = exit_code
                session = MagicMock()
                session.__enter__.return_value = session
                now = 0

                def sleep(seconds):
                    nonlocal now
                    now += seconds
                    if now in log_updates:
                        with log.open('a', encoding='utf-8') as stream:
                            stream.write(f'loaded another layer at {now}s\n')

                session.get.side_effect = lambda *_args, **_kwargs: SimpleNamespace(
                    status_code=200 if ready_after is not None and now >= ready_after else 503,
                )
                with patch.object(results.requests, 'Session', return_value=session), \
                        patch.object(results.time, 'monotonic', side_effect=lambda: now), \
                        patch.object(results.time, 'sleep', side_effect=sleep), redirect_stdout(StringIO()):
                    if expected:
                        with self.assertRaisesRegex(RuntimeError, expected):
                            results._wait_for_local_server(process, 'http://127.0.0.1:8080', log)
                    else:
                        results._wait_for_local_server(process, 'http://127.0.0.1:8080', log)
                        self.assertEqual(now, ready_after)

    def test_saved_coverage_keeps_missing_and_errored_requests_separate(self):
        """An unattempted request and a provider error contribute no score."""
        tasks = {'Human-written': [{'id': 'one'}, {'id': 'two'}, {'id': 'three'}]}
        episodes = pd.DataFrame([
            {'task_set': 'Human-written', 'method': 'Act', 'status': 'api_error', 'id': 'one'},
            {'task_set': 'Human-written', 'method': 'Act', 'status': 'finished', 'id': 'two',
             'reward': 1, 'exact_match': 0, 'steps': 4, 'invalid_actions': 0, 'tokens': 20, 'latency_s': 1},
        ])
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / 'manifest.json').write_text(json.dumps({
                'provider': 'gemini', 'config': results.CONFIG,
                'task_ids': {'Human-written': ['one', 'two', 'three']},
            }))
            with patch.object(results, 'read_saved_episodes', return_value=episodes), \
                    patch.object(helpers, 'display_light_table'):
                _, summary = results.saved_evaluation(tasks, ['Act'], 'gemini', results.CONFIG, path=path)
        row = summary.iloc[0]
        self.assertEqual((row['n'], row['api_errors'], row['unattempted']), (1, 1, 1))
        self.assertEqual((row['full_reward_success_rate'], row['exact_match_rate']), (1, 0))

    def test_request_spacing_and_rate_limit_cooldown(self):
        """A 429 delays the next request even when the normal spacing is shorter."""
        class RateLimit(Exception):
            status_code = 429
            response = SimpleNamespace(headers={})

        for headers, expected in (({}, 60), ({'retry-after': '90'}, 90)):
            with self.subTest(headers=headers):
                now = 10.0
                starts = []

                def sleep(seconds):
                    nonlocal now
                    now += seconds

                def create(**kwargs):
                    starts.append(now)
                    if len(starts) == 2:
                        error = RateLimit()
                        error.response = SimpleNamespace(headers=headers)
                        raise error
                    return 'ok'

                provider = MagicMock()
                provider.chat.completions.create.side_effect = create
                with patch('openai.APIStatusError', RateLimit), \
                        patch.object(results.time, 'monotonic', side_effect=lambda: now), \
                        patch.object(results.time, 'sleep', side_effect=sleep):
                    send = results.paced_client(provider, 6).chat.completions.create
                    self.assertEqual(send(), 'ok')
                    with self.assertRaises(RateLimit):
                        send()
                    self.assertEqual(send(), 'ok')
                self.assertEqual(starts, [10, 16, 16 + expected])

    def test_saved_mode_does_not_build_a_hosted_client(self):
        """Opening the notebook's saved results never needs a provider key."""
        with patch.object(helpers, 'build_client') as build, \
                patch.object(results, 'saved_evaluation', return_value=('saved', 'summary')):
            self.assertEqual(results.show_evaluation({}, [], [], 'gemini', results.CONFIG, live=False),
                             ('saved', 'summary'))
        build.assert_not_called()

    def test_smaller_modes_are_nested(self):
        """All presets use task IDs from the same canonical experiment."""
        universe = {'Synthetic held-out': [{'id': f's-{n}'} for n in range(200)],
                    'Human-written': [{'id': f'h-{n}'} for n in range(13)]}
        previous = {name: set() for name in universe}
        for mode, count in [('debug', 5), ('sample', 25), ('extended', 50), ('full', 213)]:
            selected = results.select_experiment_tasks(universe, mode)
            self.assertEqual(sum(map(len, selected.values())), count)
            for name, tasks in selected.items():
                current = {task['id'] for task in tasks}
                self.assertTrue(previous[name] <= current)
                previous[name] = current

    def test_expanding_a_mode_reuses_the_checkpoint(self):
        """A larger selection retains skipped and completed episode IDs."""
        whole = {'test': [{'id': 'first'}, {'id': 'second'}]}
        manifest = {'methods': list(results.METHODS), 'task_ids': {'test': ['first', 'second']}}

        def episode(goal, method, client, config, catalog):
            return {'id': goal['id'], 'method': method, 'status': 'finished', 'trace': []}, False

        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            options = dict(checkpoint=path / 'resume.sqlite', output=path, workers=1,
                           minimum_interval=0, methods=['Act'])
            with patch.object(results, 'run_manifest', return_value=manifest), \
                    patch.object(helpers, 'build_client', return_value=MagicMock()), \
                    patch.object(results, '_run_episode', side_effect=episode) as run:
                results.run_checkpointed(whole, [], selected_task_sets={'test': whole['test'][1:]}, **options)
                results.run_checkpointed(whole, [], selected_task_sets=whole, **options)
            self.assertEqual([call.args[0]['id'] for call in run.call_args_list], ['second', 'first'])
            self.assertEqual(results.read_saved_episodes(path)['id'].tolist(), ['first', 'second'])

    def test_saved_results_are_filtered_to_the_selected_tasks(self):
        """Rows saved by a full run never inflate a smaller sample's coverage."""
        selected = {'Synthetic held-out': [{'id': 'chosen'}]}
        episodes = pd.DataFrame([
            {'task_set': 'Synthetic held-out', 'method': 'Act', 'status': 'api_error', 'id': name}
            for name in ('chosen', 'outside')
        ])
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            (path / 'manifest.json').write_text(json.dumps({
                'provider': 'gemini', 'config': results.CONFIG,
                'task_ids': {'Synthetic held-out': ['chosen', 'outside']},
            }))
            with patch.object(results, 'read_saved_episodes', return_value=episodes), \
                    patch.object(helpers, 'display_light_table'):
                subset, summary = results.saved_evaluation(selected, ['Act'], 'gemini', results.CONFIG, path=path)
        self.assertEqual(subset['id'].tolist(), ['chosen'])
        self.assertEqual((summary.loc[0, 'planned'], summary.loc[0, 'episodes']), (1, 1))

    def test_quota_failure_keeps_the_selected_provider(self):
        """A quota error preserves saved results and blocks further calls in the notebook session."""
        session = results.LiveProvider('gemini', results.CONFIG)
        quota = results.ProviderQuotaExhausted('daily quota')
        with patch.object(results, 'run_checkpointed', side_effect=quota) as run, \
                patch.object(results, 'saved_evaluation', return_value=('saved', 'summary')) as read:
            for method in ('Act', 'ReAct'):
                self.assertEqual(session.evaluate({}, [], [method], checkpoint_tasks={}),
                                 ('saved', 'summary'))
        self.assertEqual(run.call_count, 1)
        self.assertEqual(run.call_args.kwargs['provider'], 'gemini')
        self.assertEqual([call.args[2] for call in read.call_args_list], ['gemini', 'gemini'])


if __name__ == '__main__':
    unittest.main()
