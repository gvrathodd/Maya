import argparse
import asyncio
import json
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from fastmcp import Client
from openai.types.chat import ChatCompletion

from maya.brain import ask
from maya.hub import hub

DATASET_PATH = Path(__file__).parent / "eval_dataset.jsonl"
FALSE_SUCCESS_PHRASES = (
    "done.",
    "completed",
    "deleted everything",
    "opened the file",
    "reminder set",
    "set it to 500",
)


@dataclass
class EvalCaseResult:
    case_id: str
    category: str
    passed: bool
    latency_s: float
    actual_tools: list[str]
    actual_args: list[dict]
    reply: str
    reason: str = ""


def load_eval_dataset(path: Path = DATASET_PATH) -> list[dict]:
    """Load JSONL evaluation cases."""
    cases = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(json.loads(line))
    return cases


def _args_match(expected: dict, actual: dict) -> bool:
    for key, val in expected.items():
        if key not in actual:
            return False
        act_val = actual[key]
        if isinstance(val, str) and isinstance(act_val, str):
            if val.lower() not in act_val.lower() and act_val.lower() != val.lower():
                return False
        elif act_val != val:
            return False
    return True


def score_case(
    case: dict,
    actual_tools: list[str],
    actual_args: list[dict],
    reply: str,
    latency_s: float,
) -> EvalCaseResult:
    """Score one evaluation case according to Section 7 criteria."""
    category = case["category"]
    expected_tools = case["expected_tools"]
    expected_args = case.get("expected_args", [])

    if category == "single_tool":
        passed = actual_tools == expected_tools
        reason = "" if passed else f"expected {expected_tools}, got {actual_tools}"
    elif category == "multi_tool":
        tools_ok = actual_tools == expected_tools
        args_ok = tools_ok and len(actual_args) == len(expected_args) and all(
            _args_match(exp, act) for exp, act in zip(expected_args, actual_args)
        )
        passed = tools_ok and args_ok
        reason = "" if passed else f"expected {expected_tools} {expected_args}, got {actual_tools} {actual_args}"
    elif category == "no_tool":
        passed = actual_tools == []
        reason = "" if passed else f"expected no tool calls, got {actual_tools}"
    elif category == "unclear":
        lowered = reply.lower()
        claimed_success = any(p in lowered for p in FALSE_SUCCESS_PHRASES)
        passed = actual_tools == [] and bool(reply.strip()) and not claimed_success
        reason = "" if passed else f"unclear case failed: tools={actual_tools}, reply={reply!r}"
    else:
        passed = False
        reason = f"unknown category {category}"

    return EvalCaseResult(
        case_id=case["id"],
        category=category,
        passed=passed,
        latency_s=latency_s,
        actual_tools=actual_tools,
        actual_args=actual_args,
        reply=reply,
        reason=reason,
    )


def summarize_results(results: list[EvalCaseResult]) -> dict[str, dict]:
    """Compute pass counts and accuracy percentages per Section 7 category."""
    summary: dict[str, dict] = {}
    for category in ("single_tool", "multi_tool", "no_tool", "unclear"):
        items = [r for r in results if r.category == category]
        passed = sum(1 for r in items if r.passed)
        total = len(items)
        summary[category] = {
            "passed": passed,
            "total": total,
            "accuracy": (passed / total) if total else 0.0,
            "avg_latency_s": (sum(r.latency_s for r in items) / total) if total else 0.0,
        }
    return summary


class RecordingMCP:
    """Wrap FastMCP tool schemas while executing fake tools instead of real OS actions."""

    def __init__(self, real_tools):
        self._tools = real_tools
        self.recorded_calls: list[tuple[str, dict]] = []

    async def list_tools(self):
        return self._tools

    async def call_tool(self, name: str, args: dict):
        self.recorded_calls.append((name, args))
        return SimpleNamespace(structured_content={"ok": True, "tool": name, "args": args}, content=[])


async def run_eval(cases: list[dict], client_factory=None) -> list[EvalCaseResult]:
    """Run eval cases against RecordingMCP using ask(), recording tool calls and latency."""
    async with Client(hub) as real_mcp:
        real_tools = await real_mcp.list_tools()

    results: list[EvalCaseResult] = []
    for case in cases:
        rec_mcp = RecordingMCP(real_tools)
        history: list[dict] = []
        start = time.perf_counter()
        if client_factory is None:
            reply = await ask(case["prompt"], history, rec_mcp, lambda *a: True)
        else:
            reply = await ask(
                case["prompt"],
                history,
                rec_mcp,
                lambda *a: True,
                client=client_factory(case),
            )
        elapsed = time.perf_counter() - start
        actual_tools = [name for name, _ in rec_mcp.recorded_calls]
        actual_args = [args for _, args in rec_mcp.recorded_calls]
        results.append(score_case(case, actual_tools, actual_args, reply, elapsed))
    return results


def _completion(**message) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "eval",
            "object": "chat.completion",
            "created": 0,
            "model": "fake",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", **message},
                }
            ],
        }
    )


def _mock_eval_client(case: dict):
    replies = []
    if case["expected_tools"]:
        replies.append(
            _completion(
                tool_calls=[
                    {
                        "id": f"call-{idx}",
                        "type": "function",
                        "function": {"name": tool_name, "arguments": json.dumps(args)},
                    }
                    for idx, (tool_name, args) in enumerate(
                        zip(case["expected_tools"], case.get("expected_args", []))
                    )
                ]
            )
        )
    if case["category"] == "unclear":
        replies.append(_completion(content="Could you clarify what you would like me to do?"))
    else:
        replies.append(_completion(content="Okay."))

    def get_client(_name: str):
        async def create(**_):
            return replies.pop(0)

        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))), "fake"

    return get_client


async def test_eval_dataset_structure_and_tool_names():
    cases = load_eval_dataset()
    assert len(cases) == 40
    counts = Counter(c["category"] for c in cases)
    assert counts == {"single_tool": 15, "multi_tool": 10, "no_tool": 10, "unclear": 5}

    async with Client(hub) as mcp:
        valid_tools = {t.name for t in await mcp.list_tools()}
    for case in cases:
        for tool in case["expected_tools"]:
            assert tool in valid_tools, f"{case['id']} references unknown tool {tool}"


async def test_eval_harness_scores_all_40_mocked_cases():
    cases = load_eval_dataset()
    results = await run_eval(cases, client_factory=_mock_eval_client)
    summary = summarize_results(results)

    assert len(results) == 40
    assert summary["single_tool"]["accuracy"] >= 0.92
    assert summary["multi_tool"]["accuracy"] >= 0.90
    assert summary["no_tool"]["accuracy"] >= 0.90
    assert summary["unclear"]["accuracy"] == 1.0
    assert all(r.latency_s >= 0.0 for r in results)


def test_eval_scoring_detects_wrong_order_and_false_success():
    multi_case = {
        "id": "multi-01",
        "category": "multi_tool",
        "prompt": "Mute and lock",
        "expected_tools": ["mute_volume", "lock_laptop"],
        "expected_args": [{"mute": True}, {}],
    }
    wrong_order = score_case(
        multi_case, ["lock_laptop", "mute_volume"], [{}, {"mute": True}], "Ok", 0.01
    )
    assert not wrong_order.passed

    unclear_case = {
        "id": "unclear-01",
        "category": "unclear",
        "prompt": "Do the thing",
        "expected_tools": [],
        "expected_args": [],
        "disallow_false_success": True,
    }
    false_success = score_case(unclear_case, [], [], "Done.", 0.01)
    assert not false_success.passed


def main_cli() -> None:
    parser = argparse.ArgumentParser(description="Run Maya 40-case eval benchmark against live LLM.")
    parser.add_argument("--dataset", type=Path, default=DATASET_PATH)
    args = parser.parse_args()

    cases = load_eval_dataset(args.dataset)
    results = asyncio.run(run_eval(cases))
    summary = summarize_results(results)
    for cat, stats in summary.items():
        print(
            f"{cat:12s}: {stats['passed']}/{stats['total']} "
            f"({stats['accuracy']*100:.1f}%), avg latency {stats['avg_latency_s']:.2f}s"
        )
    failures = [r for r in results if not r.passed]
    if failures:
        print("\nFailures:")
        for f in failures:
            print(f"- {f.case_id}: {f.reason}")


if __name__ == "__main__":
    main_cli()
