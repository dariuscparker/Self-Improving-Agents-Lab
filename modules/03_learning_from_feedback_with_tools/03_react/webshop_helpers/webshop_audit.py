"""Measure WebShop retrieval, observation size, and reference checkout offline."""
from collections import defaultdict
from pathlib import Path
from random import Random

import pandas as pd

from . import helpers as webshop
from .webshop_results import DEVELOPMENT_COUNT, MAX_REQUESTS, METHODS, SAMPLE_SYNTHETIC
from .webshop_display import episode_actions
from .webshopenv import WebShopEnv, query_from_instruction, unconfirmed_attributes

RESULT_LIMITS = (5, 10, 15, 20)


def load_audit_tasks(count=80):
    """Freeze a category-balanced development sample with one task per product."""
    products, attributes, instructions = webshop.load_webshop_raw(webshop.download_webshop_data())
    catalog, synthetic = webshop.prepare_webshop_pool(products, attributes)
    human = webshop.build_goals(catalog, instructions, attributes, requested_options_only=True)
    reserved = {goal['target_id'] for goal in human}
    # Exclude reference products from both supported held-out pool sizes.
    for size in (SAMPLE_SYNTHETIC, MAX_REQUESTS):
        _, held_out = webshop.split_synthetic_goals(synthetic, DEVELOPMENT_COUNT, size, webshop.WEBSHOP_SEED)
        reserved.update(goal['target_id'] for goal in held_out)
    categories = {product['id']: product['category'] for product in catalog}
    by_category = defaultdict(list)
    seen = set(reserved)
    shuffled = Random(webshop.WEBSHOP_SEED).sample(synthetic, len(synthetic))
    for goal in shuffled:
        asin = goal['target_id']
        if asin not in seen:
            seen.add(asin)
            by_category[categories[asin]].append(goal)
    development = []
    for index in range(max(map(len, by_category.values()))):
        for category in sorted(by_category):
            group = by_category[category]
            if index < len(group):
                development.append(group[index])
                if len(development) == count:
                    return catalog, development, synthetic + human
    raise ValueError(f'The catalog cannot supply {count} development requests.')


def purchase_reference(env, goal, *, listing_id=None):
    """Use ordinary item, option, and purchase actions once a listing is visible."""
    target = listing_id or goal['target_id']
    if target not in env.results:
        return None
    actions = [f'click[{target}]', *(f'click[{value}]' for value in goal['required_options'].values())]
    for action in actions:
        if not env.step(action)[3]['valid']:
            return None
    _, reward, _, receipt = env.step('click[Buy Now]')
    return reward, receipt['exact_match']


def retrieval_rows(catalog, tasks, *, count_tokens=None, **search_settings):
    """Rank the catalog and replay real search pages at each candidate limit."""
    env = WebShopEnv(catalog, **search_settings)
    rows = []
    for goal in tasks:
        product = env.products[goal['target_id']]
        queries = {
            'Request text': query_from_instruction(goal['instruction'], normalize='normalization' in env.search_features),
            'Oracle title': product['title'],
        }
        for source, query in queries.items():
            env.reset(goal)
            env.results_limit = len(catalog)
            env.step(f'search[{query}]')
            rank = env.results.index(product['id']) + 1 if product['id'] in env.results else None
            for limit in RESULT_LIMITS:
                env.reset(goal)
                env.results_limit = limit
                observation, _, _, _ = env.step(f'search[{query}]')
                choice_prompt = webshop._reason_candidate_prompt(goal, env) if env.results else ''
                empty = not env.results
                receipt = purchase_reference(env, goal)
                row = {
                    'task_id': goal['id'], 'category': product['category'], 'query': source,
                    'limit': limit, 'rank': rank, 'zero': empty,
                    'hit': rank is not None and rank <= limit,
                    'reciprocal_rank': 1 / rank if rank else 0,
                    'observation_chars': len(observation), 'one_shot_chars': len(choice_prompt),
                    'reference_checkout': receipt == (1.0, 1.0),
                }
                if count_tokens is not None:
                    row.update(observation_tokens=count_tokens(observation), one_shot_tokens=count_tokens(choice_prompt))
                rows.append(row)
    return pd.DataFrame(rows)


def feasibility_rows(catalog, tasks):
    """Isolate checkout from retrieval and retain every reference that falls short."""
    env = WebShopEnv(catalog)
    rows = []
    for goal in tasks:
        env.reset(goal)
        target = goal['target_id']
        if target not in env.products:
            rows.append({'task_id': goal['id'], 'source': goal['source'], 'reference': target,
                         'status': 'missing_reference', 'reward': None, 'exact_match': None})
            continue
        # Controlled fixture only. The evaluated agents always use actual search results.
        env.page, env.results = 'results', [target]
        receipt = purchase_reference(env, goal)
        reward, exact = receipt if receipt is not None else (None, None)
        status = 'full_reward' if reward == 1.0 else ('partial_reward' if receipt else 'invalid_checkout')
        unconfirmed = unconfirmed_attributes(env.products[target], goal['target_attributes']) if status != 'full_reward' else []
        rows.append({'task_id': goal['id'], 'source': goal['source'], 'reference': target,
                     'status': status, 'reward': reward, 'exact_match': exact,
                     'unconfirmed_attributes': ', '.join(unconfirmed)})
    return pd.DataFrame(rows)


def full_reward_alternatives(catalog, task):
    """Find catalog alternatives for a flagged request, independent of retrieval."""
    env = WebShopEnv(catalog)
    found = []
    for listing in catalog:
        asin = listing['id']
        if asin == task['target_id']:
            continue
        price, limit = listing['price'], task['price_limit']
        if limit is not None and (price is None or price > limit):
            continue
        if any(value.casefold() not in {v.casefold() for v in listing['options'].get(group, ())}
               for group, value in task['required_options'].items()):
            continue
        env.reset(task)
        # The feasibility probe grants visibility, then verifies the actual checkout.
        env.page, env.results = 'results', [asin]
        receipt = purchase_reference(env, task, listing_id=asin)
        if receipt is not None and receipt[0] == 1.0:
            found.append(asin)
    return found


def episode_metrics(episodes, *, planned=None, reference_shortfalls=None):
    """Report scored coverage, search behavior, and engine-reported token use by method."""
    if episodes.empty:
        return pd.DataFrame()
    reports = []
    for method, rows in episodes.groupby('method', sort=False):
        scored = rows.loc[rows['status'].ne('api_error')]
        successes = scored.loc[scored['reward'].eq(1.0)]
        retrieved = search_actions = repeated = attempted_actions = 0
        repeated_queries = repeated_results = result_searches = reopened = openings = 0
        for episode in scored.to_dict('records'):
            trace = episode['trace']
            retrieved += any(episode['target_id'] in step.get('result_ids', ()) for step in trace)
            seen, result_sets, inspected = set(), set(), set()
            for step in trace:
                action = ' '.join((step.get('action') or '').casefold().split())
                if action:
                    searched = action.startswith('search[')
                    search_actions += searched
                    repeated_queries += searched and action in seen
                    repeated += action in seen
                    attempted_actions += 1
                    seen.add(action)
                if 'result_ids' in step:
                    ids = frozenset(step['result_ids'])
                    result_searches += 1
                    repeated_results += ids in result_sets
                    result_sets.add(ids)
                opened = step.get('opened_listing')
                if opened:
                    openings += 1
                    reopened += opened in inspected
                    inspected.add(opened)
        count = len(scored)
        token_means = {}
        for field in ('input_tokens', 'output_tokens'):
            episode_counts = []
            for trace in scored['trace']:
                counts = [step.get(field) for step in trace if 'model_tokens' in step]
                if counts and all(value is not None for value in counts):
                    episode_counts.append(sum(counts))
            token_means[f'mean_{field}'] = sum(episode_counts) / len(episode_counts) if episode_counts else None
            token_means[f'{field}_coverage'] = len(episode_counts)
        reports.append({
            'method': method, 'planned': planned, 'recorded': len(rows), 'scored': count,
            'not_attempted': planned - len(rows) if planned is not None else None,
            'unscored': len(rows) - count, 'reference_shortfalls_in_planned_set': reference_shortfalls,
            'termination_counts': rows['status'].value_counts().to_dict(),
            'average_reward': scored['reward'].mean(),
            'average_incomplete_reward': scored.loc[scored['reward'].lt(1), 'reward'].mean(),
            'exact_match_rate': scored['exact_match'].mean() if 'exact_match' in scored else None,
            'full_reward_rate': len(successes) / count if count else None,
            'purchase_rate': scored['purchased_id'].notna().mean() if 'purchased_id' in scored else None,
            'average_actions': scored['steps'].mean() if 'steps' in scored else None,
            'step_limit_rate': scored['status'].eq('step_limit').mean(),
            'target_retrieval_rate': retrieved / count if count else None,
            'average_searches': search_actions / count if count else None,
            'repeat_action_rate': repeated / attempted_actions if attempted_actions else None,
            'repeat_search_rate': repeated_queries / search_actions if search_actions else None,
            'repeat_result_set_rate': repeated_results / result_searches if result_searches else None,
            'reopened_listing_rate': reopened / openings if openings else None,
            'mean_latency_s': scored['latency_s'].mean() if 'latency_s' in scored else None,
            'average_actions_per_success': successes['steps'].mean() if not successes.empty else None,
            'mean_model_tokens': scored['tokens'].mean() if 'tokens' in scored else None,
            'requests_with_model_tokens': scored['tokens'].count() if 'tokens' in scored else 0,
            **token_means,
        })
    return pd.DataFrame(reports)


def evaluation_groups(episodes, catalog, tasks, methods):
    """Report matched denominators for all, reference-validated, and flagged requests."""
    feasibility = feasibility_rows(catalog, tasks)
    achievable = set(feasibility.loc[feasibility['status'].eq('full_reward'), 'task_id'])
    all_ids = set(feasibility['task_id'])
    flagged = all_ids - achievable
    reports = []
    for label, ids in (('All requests', all_ids), ('Validated reference', achievable), ('Flagged', flagged)):
        for method in methods:
            rows = episodes.loc[episodes['id'].isin(ids) & episodes['method'].eq(method)] if not episodes.empty else episodes
            if rows.empty:
                report = pd.DataFrame([{'method': method, 'planned': len(ids), 'recorded': 0,
                                        'scored': 0, 'unscored': 0, 'not_attempted': len(ids)}])
            else:
                report = episode_metrics(rows, planned=len(ids), reference_shortfalls=len(ids & flagged))
            reports.append(report.assign(group=label))
    return pd.concat(reports, ignore_index=True)


def run_development_condition(model_url, *, results_limit, max_steps, search_features,
                              request_count=10, methods=('Act', 'ReAct'), replicate=None, client_factory=None):
    """Run one explicitly chosen condition on a frozen development subset."""
    from .webshop_results import LocalWebShopModel, evaluation_config, local_model_config, run_checkpointed, saved_evaluation

    catalog, tasks, _ = load_audit_tasks()
    if not 1 <= request_count <= len(tasks):
        raise ValueError(f'Choose between 1 and {len(tasks)} development requests.')
    task_sets = {'Development audit': tasks[:request_count]}
    config = evaluation_config(local_model_config(model_url), max_steps=max_steps,
                               results_limit=results_limit, search_features=search_features, capture_prompts=True)
    config.update(checkpoint_scope='development-audit', held_out_requests=0, development_requests=request_count)
    if replicate is not None:
        config['replicate'] = replicate
    model = LocalWebShopModel(config)
    checkpoint = model.run_dir / 'checkpoint.sqlite3'
    try:
        run_checkpointed(task_sets, catalog, checkpoint=checkpoint, output=model.run_dir, config=config,
                         client_factory=client_factory or model.client, methods=methods)
    finally:
        model.close()
    episodes = saved_evaluation(task_sets, METHODS, config, checkpoint=checkpoint)
    feasibility = feasibility_rows(catalog, task_sets['Development audit'])
    summary = episode_metrics(
        episodes, planned=request_count, reference_shortfalls=int(feasibility['status'].ne('full_reward').sum()),
    ).assign(
        results_limit=results_limit, max_steps=max_steps, replicate=replicate,
        search_features='+'.join(config['search_features']) or 'legacy',
        reward_policy=config['reward_policy'], checkpoint=str(checkpoint),
    )
    summary.to_csv(model.run_dir / 'condition_metrics.csv', index=False)
    evaluation_groups(episodes, catalog, task_sets['Development audit'], methods).to_csv(
        model.run_dir / 'group_metrics.csv', index=False,
    )
    return summary



def require_smoke(verified, model_url, checkpoint_dir):
    """Keep live comparisons behind the verified smoke run for this model and storage."""
    if verified != (model_url, checkpoint_dir):
        raise RuntimeError('Run the live smoke cell for this model and checkpoint folder first.')


def run_development_comparison(model_url, conditions, *, request_count=10):
    """Compare ReAct conditions with one shared Qwen server and the same development IDs."""
    from .webshop_results import LocalWebShopModel, local_model_config

    print(f'Maximum model calls before retries or checkpoint reuse: '
          f'{request_count * sum(condition["max_steps"] for condition in conditions)}.')
    model = LocalWebShopModel(local_model_config(model_url))
    try:
        rows = [
            run_development_condition(model_url, **condition, request_count=request_count,
                                      methods=('ReAct',), client_factory=model.client)
            for condition in conditions
        ]
    finally:
        model.close()
    return pd.concat(rows, ignore_index=True)


def show_development_results(summary):
    """Keep the notebook comparison short. The checkpoint folder holds all metrics."""
    columns = [
        'search_features', 'results_limit', 'max_steps', 'scored', 'average_reward',
        'full_reward_rate', 'target_retrieval_rate', 'purchase_rate', 'step_limit_rate',
        'average_actions', 'repeat_search_rate', 'reopened_listing_rate',
        'mean_input_tokens', 'mean_output_tokens', 'mean_latency_s',
    ]
    table = summary.reindex(columns=columns).round(3)
    webshop.display_light_table(table.astype(object).where(table.notna(), '—'))


def show_held_out_results(experiment):
    """Display and save held-out metrics, including the feasibility groups."""
    from .webshop_results import saved_evaluation

    methods = ('Reason-only', 'Act', 'ReAct')
    episodes = saved_evaluation(experiment.evaluation_sets, methods, experiment.local_model.config,
                                checkpoint=experiment.checkpoint)
    if episodes.empty:
        print('No held-out results have been saved for these settings.')
        return
    tasks = [task for rows in experiment.evaluation_sets.values() for task in rows]
    grouped = evaluation_groups(episodes, experiment.catalog, tasks, methods)
    grouped.to_csv(experiment.local_model.run_dir / 'held_out_group_metrics.csv', index=False)
    columns = ['group', 'method', 'planned', 'scored', 'unscored', 'average_reward',
               'average_incomplete_reward', 'full_reward_rate', 'exact_match_rate', 'target_retrieval_rate', 'purchase_rate',
               'average_actions', 'mean_input_tokens', 'mean_output_tokens', 'mean_latency_s']
    table = grouped.reindex(columns=columns).round(3)
    webshop.display_light_table(table.astype(object).where(table.notna(), '—'))

    # Show a compact chart while retaining the group counts and coverage in the table.
    import matplotlib.pyplot as plt

    overview = grouped.loc[grouped['group'].eq('All requests') & grouped['scored'].gt(0)]
    if overview.empty:
        return
    axis = overview.set_index('method')[['average_reward', 'full_reward_rate']].plot.bar(
        rot=0, color=['#356d95', '#4e9679'], ylim=(0, 1), figsize=(7, 3),
    )
    axis.set_ylabel('Score or rate')
    axis.set_xlabel('')
    plt.show()


def run_live_smoke(model_url, *, replicate='smoke'):
    """Run four real development episodes and verify their saved exchanges and resume."""
    from .webshop_results import read_saved_episodes

    settings = dict(results_limit=5, max_steps=12, search_features=(), request_count=2, replicate=replicate)
    print('Smoke test maximum: 48 model calls before retries or checkpoint reuse.', flush=True)
    summary = run_development_condition(model_url, **settings)
    if len(summary) != 2 or not summary['scored'].eq(2).all():
        raise RuntimeError('Smoke test needs two scored episodes per method. Inspect the checkpoint and server log.')
    run_dir = Path(summary.iloc[0]['checkpoint']).parent
    rows = read_saved_episodes(run_dir)
    for episode in rows.to_dict('records'):
        trace = episode['trace']
        if not any(step.get('valid') and step.get('action') for step in trace):
            raise RuntimeError(f'Smoke test found no accepted actions for {episode["method"]} {episode["id"]}.')
        page = 'home'
        for index, step in enumerate(trace):
            expected = settings['max_steps'] - index
            user_input = step.get('model_input', {}).get('user', '')
            if (not step.get('model_output') or not step.get('model_tokens')
                    or step.get('input_tokens') is None or step.get('output_tokens') is None
                    or step.get('remaining_turns') != expected
                    or episode['instruction'] not in user_input
                    or step.get('page_before') != page
                    or f'Turns remaining, including this one: {expected}\n' not in user_input
                    or (index and trace[index - 1]['observation'] not in user_input)):
                raise RuntimeError(f'Smoke test found an incomplete model exchange for {episode["id"]}, step {index + 1}.')
            page = step['page_after']
        if sum(step['model_tokens'] for step in trace) != episode['tokens']:
            raise RuntimeError(f'Smoke test found inconsistent token counts for {episode["id"]}.')

    def unexpected_client():
        raise RuntimeError('Checkpoint recovery attempted to score an already completed smoke episode.')

    run_development_condition(model_url, **settings, client_factory=unexpected_client)
    print(f'Live smoke traces and resume verified at {run_dir}.', flush=True)
    if rows['purchased_id'].isna().all():
        print('None of these smoke episodes reached checkout.')
    episode = rows.loc[rows['method'].eq('ReAct')].iloc[0].to_dict()
    print(episode_actions(episode, details=True), flush=True)
    return summary


def explain_archived_results(episode_frames, task_sets):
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


def main():
    """Export all eight retrieval conditions and checkout feasibility without an LLM."""
    from argparse import ArgumentParser
    from itertools import combinations

    from .webshop_results import MODULE_DIR
    from .webshopenv import SEARCH_FEATURES

    parser = ArgumentParser(description=main.__doc__)
    parser.add_argument('--output', type=Path, default=MODULE_DIR / 'results' / 'audit')
    parser.add_argument('--tokenizer', type=Path, help='Optional Qwen tokenizer.json for prompt-text token counts.')
    parser.add_argument('--review-alternatives', action='store_true',
                        help='Check every catalog listing for full reward on flagged requests.')
    args = parser.parse_args()
    output = args.output
    count_tokens = None
    if args.tokenizer is not None:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.tokenizer))

        def count_tokens(text):
            return len(tokenizer.encode(text, add_special_tokens=False).ids)

    output.mkdir(parents=True, exist_ok=True)
    catalog, development, tasks = load_audit_tasks()
    variants = [features for size in range(len(SEARCH_FEATURES) + 1) for features in combinations(SEARCH_FEATURES, size)]
    rows = pd.concat([
        retrieval_rows(catalog, development, search_features=features, count_tokens=count_tokens).assign(features='+'.join(features) or 'legacy')
        for features in variants
    ], ignore_index=True)
    rows.to_csv(output / 'retrieval.csv', index=False)
    feasibility = feasibility_rows(catalog, tasks)
    feasibility.to_csv(output / 'feasibility.csv', index=False)
    if args.review_alternatives:
        flagged = feasibility.loc[feasibility['status'].ne('full_reward')].copy()
        by_id = {task['id']: task for task in tasks}
        flagged['in_development'] = flagged['task_id'].isin({task['id'] for task in development})
        flagged['full_reward_alternatives'] = flagged['task_id'].map(
            lambda task_id: ', '.join(full_reward_alternatives(catalog, by_id[task_id])),
        )
        flagged.to_csv(output / 'flagged_feasibility.csv', index=False)
    print(f'Offline audit written to {output}')


if __name__ == '__main__':
    main()
