"""Exercise both MCP tools over the real notebook socket with a synthetic robot."""
from contextlib import closing
from pathlib import Path
import json
import subprocess
import sys
import time

import pytest

from tests.rig import rig
from uni_mapx.notebook import EpisodeSandbox
from uni_mapx.repl_agent import ReplEpisodeAgent


ADAPTER = Path(__file__).resolve().parents[1] / "services" / "decision_tools.py"


def call(path, tool, **arguments):
    message = dict(jsonrpc="2.0", id=1, method="tools/call", params=dict(name=tool, arguments=arguments))
    line = subprocess.check_output(
        [sys.executable, "-B", str(ADAPTER), path],
        input=json.dumps(message) + "\n", text=True, timeout=12,
    )
    return json.loads(line)["result"]


SETUP = """
from pathlib import Path
import fractions
saved = 6
state['prior'] = 7
def product(x):
    return saved*x
Path('/tmp/saved').write_text('ready')
"""
CHECK = """
assert Path('/tmp/saved').read_text() == 'ready'
assert fractions.Fraction(2, 2) == 1
product(state['prior'])
"""


@pytest.mark.parametrize("code", [
    "for i in range(800): ctrl.budget_status()",
    "while True: pass",
    "import time; time.sleep(8)",
])
def test_one_deadline_per_probe(code, monkeypatch):
    with rig() as ctrl, closing(EpisodeSandbox(ctrl)) as book, book.listening() as path:
        visits = []

        def query():
            visits.append(time.monotonic())
            time.sleep(.005)
            return 1

        monkeypatch.setattr(ctrl, "budget_status", query)
        with book.decision():
            assert not call(path, "python", code=SETUP)["isError"]
            worker = book.proc
            book.PROBE_TIMEOUT_S = .35
            start = time.monotonic()
            out = call(path, "python", code="state['partial'] = 1\n" + code)
            elapsed = time.monotonic() - start
            msg = out["content"][0]["text"]
            assert out["isError"] and "TimeoutError" in msg and "Partial changes" in msg
            assert elapsed < 2 and worker.poll() is None and book.proc is worker
            if "budget_status" in code:
                assert 1 < len(visits) < 800
            print(f"soft interruption after {elapsed:.3f}s, {len(visits)} RPCs, worker preserved")
            book.PROBE_TIMEOUT_S = 10
            assert "42" in call(path, "python", code=CHECK)["content"][0]["text"]
            pose = call(path, "skill", name="get_tcp_pose", kwargs={"arm": "left"})
            assert not pose["isError"] and "88.82" in pose["content"][0]["text"]
            assert not ctrl.bridge.actions
            agent = object.__new__(ReplEpisodeAgent)
            agent.ctrl, agent.ledger, agent.sandbox = ctrl, ctrl.ledger, book
            summary, _ = agent._build_full_mrsl_recovery_prompt("", [], [])
            assert "Partial changes" in summary and "prior" in summary and "partial" in summary
            assert "100% intact" not in summary
        assert not ctrl.bridge.query_only
        book.PROBE_TIMEOUT_S = .01
        ok, text = book.execute("import time\ntime.sleep(.05)\nctrl.open_gripper('left', target_gap_mm=40)")
        assert ok and ctrl.bridge.step_count == 4, text


def test_late_skill_result_is_discarded(monkeypatch):
    with rig() as ctrl, closing(EpisodeSandbox(ctrl)) as book, book.listening() as path, book.decision():
        assert not call(path, "python", code=SETUP)["isError"]
        prior = book.proc
        visits = []

        def slow_query():
            visits.append(1)
            time.sleep(.3)
            return "late answer"

        monkeypatch.setattr(ctrl, "budget_status", slow_query)
        book.PROBE_TIMEOUT_S = .15
        book.INTERRUPT_GRACE_S = .1
        out = call(path, "skill", name="budget_status")
        assert out["isError"] and "TimeoutError" in out["content"][0]["text"]
        assert "late answer" not in str(out)
        assert book.proc is prior and visits == [1] and not ctrl.bridge.actions
        book.PROBE_TIMEOUT_S = 10
        assert "42" in call(path, "python", code=CHECK)["content"][0]["text"]
        ok, text = book.execute("print(product(state['prior']))")
        assert ok and text == "42"


def test_hard_interrupt_and_recovery_prompt():
    with rig() as ctrl, closing(EpisodeSandbox(ctrl)) as book, book.listening() as path, book.decision():
        assert not call(path, "python", code=SETUP)["isError"]
        prior = book.proc
        book.PROBE_TIMEOUT_S = .2
        book.INTERRUPT_GRACE_S = .3
        start = time.monotonic()
        out = call(path, "python", code="import signal\nsignal.signal(signal.SIGALRM,signal.SIG_IGN)\nwhile True: pass")
        elapsed = time.monotonic() - start
        text = out["content"][0]["text"]
        assert out["isError"] and "TimeoutError" in text and "restarted" in text and "cleared" in text
        assert .5 <= elapsed < 3 and book.proc is not prior and prior.poll() is not None
        print(f"hard restart after {elapsed:.3f}s, prior worker terminated")
        book.PROBE_TIMEOUT_S = 10
        check = """from pathlib import Path
assert 'product' not in globals() and not state
assert not Path('/tmp/saved').exists()
assert Path(WORK_DIR, 'skills/INDEX.md').exists()
6*7"""
        assert "42" in call(path, "python", code=check)["content"][0]["text"]
        agent = object.__new__(ReplEpisodeAgent)
        agent.ctrl, agent.ledger, agent.sandbox = ctrl, ctrl.ledger, book
        prompt, _ = agent._build_full_mrsl_recovery_prompt("", [], [])
        assert "100% intact" not in prompt and "restarted" in prompt and "state keys []" in prompt
        assert not ctrl.bridge.actions and not ctrl.bridge.query_only
