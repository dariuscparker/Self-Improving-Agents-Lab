"""Live notebook output and readable transcripts for checkpointed WebShop episodes."""
from contextvars import copy_context
from html import escape
from threading import Event, Lock, Thread
from time import monotonic


def episode_actions(episode, *, details=False, include_raw=True, observation_limit=None):
    """Format the store actions and model decisions from one saved episode."""
    label = 'Act-only' if episode['method'] == 'Act' else episode['method']
    status = episode.get('error') or episode['status']
    reward = episode.get('reward')
    score = f' | reward {reward:.3f}' if reward is not None else ''
    lines = [f"{label} · {episode['id']} · {status}{score}", episode.get('instruction', '')]
    for step in episode.get('trace') or []:
        action = step.get('action') or 'No valid action parsed'
        outcome = ' (rejected)' if not step.get('valid', True) else ''
        if step.get('thought'):
            lines.append(f"   Thought: {step['thought']}")
        lines.append(f"{step['step']}. {action}{outcome}")
        if step.get('model_choice'):
            lines.append(f"   Model choice: {step['model_choice']}")
        if details and (include_raw or not step.get('action')) and step.get('model_output'):
            lines.append(f"   Raw model reply: {step['model_output']}")
        if details and (observation := step.get('observation')):
            if observation_limit is not None and len(observation) > observation_limit:
                observation = observation[:observation_limit].rstrip() + '…'
            lines.append(f"   Observation: {observation}")
    if not episode.get('trace'):
        lines.append('No actions were recorded for this attempt.')
    return '\n'.join(lines)


def display_agent_example(panels, *, full_prompt=None, scroll=False):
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


def _notebook_renderer():
    """Return the Jupyter renderer when executing inside a notebook kernel."""
    try:
        from IPython import get_ipython
        from IPython.display import HTML, display
    except ImportError:
        return None
    if getattr(get_ipython(), 'kernel', None) is None:
        return None

    def render(body, handle):
        panel = HTML('<div style="background:#f5f8fc;color:#182536;border:1px solid #c7d3e1;'
                     'border-radius:8px;padding:10px 12px;max-width:700px">' + body + '</div>')
        if handle is None:
            return display(panel, display_id=True)
        handle.update(panel)
        return handle

    return render


class LocalEvaluationDisplay:
    """Refresh one progress panel on a timer and replace the latest episode panel as it finishes."""

    def __init__(self, interval):
        self.interval = interval
        self.render = _notebook_renderer()
        self.progress_handle = self.trace_handle = None
        self.started = monotonic()
        self.stopped = Event()
        self.lock = Lock()
        self.state = None
        self.thread = None

    def __enter__(self):
        # Carry the cell's display context into the background heartbeat.
        context = copy_context()
        self.thread = Thread(target=context.run, args=(self._heartbeat,), daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stopped.set()
        self.thread.join()

    def status(self, label, scored, total, message, *, show=False):
        """Remember the current status and optionally display it immediately."""
        with self.lock:
            self.state = label, scored, total, message
            if show:
                self._show_progress()

    def _heartbeat(self):
        """Publish progress during long model calls without moving inference off the kernel thread."""
        while not self.stopped.wait(self.interval):
            with self.lock:
                if self.state is not None:
                    self._show_progress()

    def _show_progress(self):
        label, scored, total, message = self.state
        status = f'{message} · {int(monotonic() - self.started)}s elapsed'
        if self.render is None:
            print(f'{label} | {scored}/{total} scored | {status}', flush=True)
            return
        body = (f'<strong>{escape(label)} · {scored}/{total} scored</strong><br>'
                f'<progress style="width:100%;accent-color:#197477" value="{scored}" max="{max(total, 1)}" '
                f'aria-label="{escape(label)} evaluation progress"></progress>'
                f'<div>{escape(status)}</div>')
        self.progress_handle = self.render(body, self.progress_handle)

    def latest(self, episode):
        """Replace the displayed transcript after the episode has been committed."""
        text = episode_actions(episode)
        if self.render is None:
            print(text, flush=True)
            return
        body = ('<strong>Latest recorded episode</strong>'
                '<pre style="white-space:pre-wrap;max-height:260px;overflow:auto;margin-bottom:0">'
                f'{escape(text)}</pre>')
        self.trace_handle = self.render(body, self.trace_handle)
