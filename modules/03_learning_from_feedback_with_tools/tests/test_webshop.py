"""Verify WebShop scoring, protocol parsing, and checkpoint behavior offline."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
import sqlite3
import subprocess
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import current_thread
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / '03_react'))
from webshop_helpers import helpers
from webshop_helpers.webshopenv import WebShopEnv
from webshop_helpers import webshop_results as results


class WebShopTests(unittest.TestCase):
    """Cover the pieces that connect stored tasks, model choices, and evaluation."""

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
    def test_checkpoint_resumes_only_provider_errors(self):
        """A resume keeps scored episodes and replaces failed model attempts."""
        task_sets = {'test': [{'id': 'test'}]}
        def episode(goal, method, client, config, catalog):
            status = 'api_error' if method == 'ReAct' else 'finished'
            return {'id': goal['id'], 'method': method, 'status': status, 'trace': []}, False

        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            manifest = {'methods': list(results.METHODS), 'task_ids': {'test': ['test']}}
            kwargs = dict(checkpoint=path / 'resume.sqlite', output=path, config=results.CONFIG, client_factory=MagicMock())
            with patch.object(results, 'run_manifest', return_value=manifest), \
                    patch.object(results, '_run_episode', side_effect=episode):
                results.run_checkpointed(task_sets, [], **kwargs)
            with patch.object(results, 'run_manifest', return_value=manifest), \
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
            options = dict(config=config, methods=['ReAct'], client_factory=MagicMock())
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

    def test_gpu_probe_accepts_a100_and_wsl_driver_path(self):
        """An A100 is supported, including when WSL's utility directory is absent from PATH."""
        wsl_smi = '/usr/lib/wsl/lib/nvidia-smi'
        for executable, expected in (('/usr/bin/nvidia-smi', '/usr/bin/nvidia-smi'), (None, wsl_smi)):
            with self.subTest(executable=executable), \
                    patch.object(results.platform, 'release', return_value='microsoft-standard-WSL2'), \
                    patch.object(results, 'which', return_value=executable), \
                    patch.object(results.Path, 'is_file', return_value=True), \
                    patch.object(results.subprocess, 'check_output', return_value='NVIDIA A100, 8.0\n') as query, \
                    redirect_stdout(StringIO()) as output:
                self.assertEqual(results._cuda_architecture(), '80')
                self.assertIn('NVIDIA A100', output.getvalue())
                self.assertEqual(query.call_args.args[0][0], expected)

    def test_gpu_probe_explains_wrong_kernel_or_driver_error(self):
        """A missing utility identifies WSL, and a failing utility preserves its diagnostic."""
        with patch.object(results.platform, 'release', return_value='microsoft-standard-WSL2'), \
                patch.object(results, 'which', return_value=None), \
                patch.object(results.Path, 'is_file', return_value=False), \
                self.assertRaisesRegex(RuntimeError, 'WSL kernel.*Select Kernel.*L4'):
            results._cuda_architecture()

        driver_error = subprocess.CalledProcessError(1, ['nvidia-smi'], output='NVIDIA driver unavailable')
        with patch.object(results, 'which', return_value='/usr/bin/nvidia-smi'), \
                patch.object(results.subprocess, 'check_output', side_effect=driver_error), \
                self.assertRaisesRegex(RuntimeError, 'NVIDIA driver unavailable'):
            results._cuda_architecture()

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

    def test_guided_navigation_flags_repeated_results_for_both_agents(self):
        """Shared navigation feedback reaches both policies and preserves the agent's control."""
        products = [{
            'id': 'visible', 'title': 'Blue shirt', 'category': 'tops', 'product_category': 'clothing',
            'description': 'Cotton shirt', 'attributes': [], 'price': 9, 'price_text': '$9',
            'options': {'color': ['Blue']},
        }]
        goal = {
            'id': 'task', 'instruction': 'Buy a blue cotton shirt under $20',
            'target_id': 'private-reference', 'target_attributes': ['cotton'],
            'required_options': {'color': 'Blue'}, 'price_limit': 20,
        }
        config = {**results.CONFIG, 'navigation_policy': helpers.GUIDED_NAVIGATION_POLICY}
        actions = ['search[shirt]', 'search[blue shirt]', 'click[visible]', 'click[Blue]', 'click[Buy Now]']
        for method in ('Act', 'ReAct'):
            with self.subTest(method=method):
                prompts = []

                def reply(_client, system, prompt, _config, **_usage):
                    turn = len(prompts)
                    prompts.append(prompt)
                    self.assertNotIn(goal['target_id'], prompt)
                    self.assertIn(f'Turns remaining, including this one: {12 - turn}', prompt)
                    if turn == 2:
                        self.assertIn('This search returned listings you have already seen', prompt)
                    if turn >= 3:
                        self.assertIn('Listing IDs inspected: visible', prompt)
                    thought = 'Thought: Look at the options before buying.\n' if method == 'ReAct' and turn == 2 else ''
                    if method == 'ReAct':
                        self.assertIn('write one short Thought:', system)
                    return f'{thought}Action: {actions[turn]}', None, 0.0

                with patch.object(helpers, 'ask_model', side_effect=reply):
                    result = helpers.model_episode(goal, method, None, config, products)
                self.assertEqual(result['reward'], 1.0)
                self.assertEqual(result['steps'], 5)
                self.assertEqual(result['trace'][1]['repeated_search'], True)
                self.assertEqual(result['trace'][2]['opened_listing'], 'visible')

    def test_distinct_searches_also_prompt_listing_inspection(self):
        """Varying the search results still triggers feedback when no listing is opened."""
        memory = helpers.ShoppingMemory()
        env = SimpleNamespace(page='results', results=['one'])
        observation, repeated, _ = memory.observe('search[shirt]', 'home', env, 'Results', True)
        self.assertFalse(repeated)
        self.assertNotIn('without opening', observation)
        env.results = ['one', 'two']
        observation, repeated, _ = memory.observe('search[blue shirt]', 'results', env, 'Results', True)
        self.assertFalse(repeated)
        self.assertIn('searched 2 times without opening a listing', observation)
        env.page, env.current = 'item', 'two'
        memory.observe('click[two]', 'results', env, 'Item [two]', True)
        self.assertEqual(memory.searches_since_opening, 0)

    def test_navigation_counts_from_original_traces(self):
        """An old trace can be analyzed without rerunning the model."""
        trace = [
            {'action': 'search[shirt]', 'valid': True, 'observation': 'Search results\n[B001] Shirt'},
            {'action': 'search[t-shirt]', 'valid': True, 'observation': 'Search results\n[B001] Shirt'},
            {'action': 'click[b001]', 'valid': True, 'observation': 'Item [B001] Shirt'},
            {'action': 'click[blue]', 'valid': True, 'observation': 'Selected color: blue\nItem [B001] Shirt'},
            {'action': 'search[jeans]', 'valid': False, 'observation': 'Search unavailable on item page.'},
        ]
        self.assertEqual(results._navigation_counts(trace), (2, 1, 1))

    def test_local_client_reconnects_once_after_exit(self):
        """A dead local server can restart before the retry of the same model call."""
        import openai

        config = results.local_model_config('https://huggingface.co/example/model/resolve/main/model.gguf')
        model = results.LocalWebShopModel(config)
        old_client, new_client = MagicMock(), MagicMock()
        old_client.chat.completions.create.side_effect = openai.APIConnectionError(request=MagicMock())
        new_client.chat.completions.create.return_value = 'next reply'
        starts = []

        def start():
            starts.append(len(starts))
            model.process = MagicMock()
            model.process.poll.return_value = -9 if len(starts) == 1 else None
            model.base_url = f'http://127.0.0.1:{8000 + len(starts)}'

        with redirect_stdout(StringIO()), patch.object(model, 'start', side_effect=start), \
                patch.object(model, 'close'), patch.object(openai, 'OpenAI', side_effect=[old_client, new_client]):
            client = model.client()
            with self.assertRaises(openai.APIConnectionError):
                client.chat.completions.create()
            self.assertEqual(client.chat.completions.create(), 'next reply')
            client.close()
        self.assertEqual(len(starts), 2)
        old_client.close.assert_called_once()
        new_client.close.assert_called_once()

    def test_expanding_the_selection_reuses_the_checkpoint(self):
        """A larger selection retains skipped and completed episode IDs."""
        whole = {'test': [{'id': 'first'}, {'id': 'second'}]}
        manifest = {'methods': list(results.METHODS), 'task_ids': {'test': ['first', 'second']}}

        def episode(goal, method, client, config, catalog):
            return {'id': goal['id'], 'method': method, 'status': 'finished', 'trace': []}, False

        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            options = dict(checkpoint=path / 'resume.sqlite', output=path, config=results.CONFIG,
                           client_factory=MagicMock(), methods=['Act'])
            with patch.object(results, 'run_manifest', return_value=manifest), \
                    patch.object(results, '_run_episode', side_effect=episode) as run:
                results.run_checkpointed(whole, [], selected_task_sets={'test': whole['test'][1:]}, **options)
                results.run_checkpointed(whole, [], selected_task_sets=whole, **options)
            self.assertEqual([call.args[0]['id'] for call in run.call_args_list], ['second', 'first'])
            self.assertEqual(results.read_saved_episodes(path)['id'].tolist(), ['first', 'second'])

    def test_saved_results_are_filtered_to_the_selected_tasks(self):
        """A smaller selection reads only the requested rows from a checkpoint."""
        selected = {'Synthetic held-out': [{'id': 'chosen'}]}
        manifest = {
            'provider': 'local', 'config': results.CONFIG,
            'task_ids': {'Synthetic held-out': ['chosen', 'outside']},
        }
        with TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / 'checkpoint.sqlite3'
            with sqlite3.connect(checkpoint) as connection:
                connection.execute('CREATE TABLE run (manifest TEXT NOT NULL)')
                connection.execute('INSERT INTO run VALUES (?)', (json.dumps(manifest),))
                connection.execute('CREATE TABLE episodes (ordering INTEGER PRIMARY KEY, row TEXT NOT NULL)')
                for index, name in enumerate(('chosen', 'outside')):
                    row = {'task_set': 'Synthetic held-out', 'method': 'Act', 'status': 'api_error',
                           'id': name, 'reward': None}
                    connection.execute('INSERT INTO episodes VALUES (?, ?)', (index, json.dumps(row)))
            subset = results.saved_evaluation(selected, ['Act'], results.CONFIG, checkpoint=checkpoint)
        self.assertEqual(subset['id'].tolist(), ['chosen'])
        self.assertEqual(results._completion_metrics(subset, 1)['Unscored'], 1)

    def test_reward_averages_include_completed_tasks_only_in_the_overall_mean(self):
        """Both light tables include the overall mean and keep unscored requests separate."""
        episodes = pd.DataFrame([
            {'task_set': 'Synthetic held-out', 'status': 'finished', 'reward': 1.0},
            {'task_set': 'Synthetic held-out', 'status': 'finished', 'reward': 0.5},
            {'task_set': 'Synthetic held-out', 'status': 'step_limit', 'reward': 0.0},
            {'task_set': 'Human-written', 'status': 'api_error', 'reward': None},
        ])
        tasks = {'Synthetic held-out': ['a', 'b', 'c', 'd'], 'Human-written': ['e']}
        incomplete = 'Average reward on incomplete tasks'
        overall = 'Average reward on all scored tasks'
        with patch.object(helpers, 'display_light_table') as display:
            results._display_agent_completion_results(episodes, tasks)
            individual = display.call_args.args[0].set_index('Request type')
            comparison = results.display_completion_results({'ReAct': episodes}, tasks)
        self.assertEqual(individual.loc['Overall', [incomplete, overall, 'Unscored']].tolist(),
                         ['0.250', '0.500', 2])
        self.assertEqual(individual.loc['Human-written', overall], '—')
        self.assertEqual(comparison.set_index('Metric').loc[overall, 'ReAct'], '0.500')
        self.assertEqual(results._completion_metrics(episodes.iloc[:1], 1)[overall], '1.000')
        self.assertEqual(results._completion_metrics(episodes.iloc[:1], 1)[incomplete], '—')

    def test_teaching_comparison_counts_scored_purchases_and_available_tokens(self):
        """The teaching table keeps incomplete runs visible and excludes transport errors."""
        rows = pd.DataFrame([
            dict(status='finished', reward=0.5, purchased_id='item', steps=6, tokens=100),
            dict(status='step_limit', reward=0.0, purchased_id=None, steps=20, tokens=None),
            dict(status='api_error', reward=None, purchased_id=None, steps=None, tokens=None),
        ])
        table = results._teaching_metrics({'ReAct': rows}, planned=3).set_index('Agent')
        react = table.loc['ReAct']
        self.assertEqual(react['Scored'], 2)
        self.assertEqual(react['Average reward'], 0.25)
        self.assertEqual(react['Full-reward success rate'], 0)
        self.assertEqual(react['Purchase completion rate'], 0.5)
        self.assertEqual(react['Average actions'], 13)
        self.assertEqual(react['Average model tokens'], 100)
        self.assertTrue(pd.isna(table.loc['Act-only', 'Average reward']))

    def test_reward_and_search_revisions_use_separate_checkpoints(self):
        """Changing scoring, result limits, or action budgets cannot reuse old scores."""
        model = 'https://huggingface.co/example/weights/resolve/main/model.gguf'
        old = {**results.local_model_config(model), 'navigation_policy': helpers.GUIDED_NAVIGATION_POLICY}
        settings = [
            old,
            results.evaluation_config(old),
            results.evaluation_config(old, results_limit=10),
            results.evaluation_config(old, max_steps=20),
            results.evaluation_config(old, search_features=('options',)),
        ]
        paths = {results.LocalWebShopModel(config).run_dir.name for config in settings}
        self.assertEqual(len(paths), len(settings))
        self.assertEqual(settings[1]['reward_policy'], results.REWARD_POLICY)


if __name__ == '__main__':
    unittest.main()
