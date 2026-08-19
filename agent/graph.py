"""The healing agent's control loop, as a LangGraph state graph.

run_test --(pass)--> done
    |(fail)
    v
snapshot_dom -> diagnose_and_fix -> apply_patch -> verify_fix
                                                        |
                                        (pass) --------+--> open_pr
                                        (fail, attempts < max) --> diagnose_and_fix (retry)
                                        (fail, attempts >= max) --> give_up
"""
import json
from pathlib import Path
from typing import TypedDict

from langgraph.graph import StateGraph, END

from agent.models import diagnosis_model
from agent.prompts import DIAGNOSIS_PROMPT, RETRY_SUFFIX
from agent.tools import (
    run_test,
    snapshot_dom,
    apply_patch,
    PatchError,
    create_fix_branch,
    commit_fix,
    NothingToCommitError,
    push_branch,
    open_github_pr,
)

MAX_ATTEMPTS = 3


class HealState(TypedDict, total=False):
    test_path: str
    target_url: str
    repo_dir: str
    github_repo: str | None
    github_token: str | None
    base_branch: str

    attempt: int
    passed: bool
    error_summary: str
    dom_elements: list[str]

    root_cause: str
    fixable: bool
    old_str: str
    new_str: str
    confidence: str

    branch_name: str
    diff: str
    pr_url: str | None
    status: str  # human-readable final status for the CLI to print


def node_run_test(state: HealState) -> HealState:
    result = run_test(state["test_path"], env={"TARGET_URL": state["target_url"]})
    return {
        **state,
        "passed": result.passed,
        "error_summary": result.error_summary,
    }


def node_snapshot_dom(state: HealState) -> HealState:
    elements = snapshot_dom(state["target_url"])
    return {**state, "dom_elements": [e.as_prompt_line() for e in elements]}


def node_diagnose_and_fix(state: HealState) -> HealState:
    test_source = Path(state["test_path"]).read_text()
    prompt = DIAGNOSIS_PROMPT
    if state.get("attempt", 0) > 0:
        prompt += RETRY_SUFFIX.format(
            prev_old_str=state.get("old_str", ""),
            prev_new_str=state.get("new_str", ""),
            prev_result="still failing after this change was applied",
        )

    model = diagnosis_model()
    human = (
        f"TEST FILE ({state['test_path']}):\n{test_source}\n\n"
        f"PYTEST FAILURE OUTPUT:\n{state['error_summary']}\n\n"
        f"LIVE PAGE ELEMENTS:\n" + "\n".join(state.get("dom_elements", []))
    )
    response = model.invoke([("system", prompt), ("human", human)])

    text = str(response.content).strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[4:] if text.lower().startswith("json") else text
    start, end = text.find("{"), text.rfind("}")
    parsed = json.loads(text[start:end + 1])

    return {
        **state,
        "root_cause": parsed.get("root_cause", ""),
        "fixable": bool(parsed.get("fixable", False)),
        "old_str": parsed.get("old_str", ""),
        "new_str": parsed.get("new_str", ""),
        "confidence": parsed.get("confidence", "low"),
    }


def node_apply_patch(state: HealState) -> HealState:
    attempt = state.get("attempt", 0) + 1
    branch_name = state.get("branch_name") or f"agent/fix-{Path(state['test_path']).stem}"

    if attempt == 1:
        try:
            create_fix_branch(branch_name, cwd=state["repo_dir"])
        except RuntimeError:
            pass  # branch may already exist from a previous run; continue on it

    try:
        diff = apply_patch(state["test_path"], state["old_str"], state["new_str"])
    except PatchError as exc:
        return {**state, "attempt": attempt, "status": f"give_up: {exc}"}

    return {**state, "attempt": attempt, "branch_name": branch_name, "diff": diff}


def node_verify_fix(state: HealState) -> HealState:
    result = run_test(state["test_path"], env={"TARGET_URL": state["target_url"]})
    return {**state, "passed": result.passed, "error_summary": result.error_summary}


def node_open_pr(state: HealState) -> HealState:
    try:
        commit_fix(
            state["test_path"],
            f"agent: fix broken selector in {Path(state['test_path']).name}\n\n{state['root_cause']}",
            cwd=state["repo_dir"],
        )
    except NothingToCommitError:
        pass  # identical fix already committed by an earlier run — go on to the PR
    except RuntimeError as exc:
        return {**state, "pr_url": None,
                "status": f"fix verified locally but commit failed: {exc}"}

    pushed = True
    try:
        push_branch(state["branch_name"], cwd=state["repo_dir"])
    except RuntimeError as exc:
        pushed = False
        push_error = str(exc)

    body = (
        f"**Root cause:** {state['root_cause']}\n\n"
        f"**Confidence:** {state['confidence']}\n\n"
        f"**Diff:**\n```diff\n{state['diff']}\n```\n\n"
        f"_Opened automatically by the self-healing test agent after verifying "
        f"the fix locally (test passed after {state['attempt']} attempt(s))._"
    )
    if not pushed:
        return {**state, "pr_url": None,
                "status": f"fix committed locally on {state['branch_name']}, but push failed: {push_error}"}

    result = open_github_pr(
        repo=state.get("github_repo"),
        token=state.get("github_token"),
        branch=state["branch_name"],
        base=state.get("base_branch", "main"),
        title=f"Auto-fix: broken selector in {Path(state['test_path']).name}",
        body=body,
    )
    if result.created:
        return {**state, "pr_url": result.url, "status": f"PR opened: {result.url}"}
    return {**state, "pr_url": None,
            "status": f"fix committed and pushed to {state['branch_name']}, but PR not created: {result.reason}"}


def node_give_up(state: HealState) -> HealState:
    reason = state.get("status") or f"root cause not auto-fixable: {state.get('root_cause', 'unknown')}"
    return {**state, "status": f"could not auto-heal: {reason}"}


def route_after_run_test(state: HealState) -> str:
    return "done" if state["passed"] else "snapshot_dom"


def route_after_diagnose(state: HealState) -> str:
    return "apply_patch" if state.get("fixable") else "give_up"


def route_after_apply_patch(state: HealState) -> str:
    return "give_up" if state.get("status", "").startswith("give_up") else "verify_fix"


def route_after_verify(state: HealState) -> str:
    if state["passed"]:
        return "open_pr"
    if state.get("attempt", 0) >= MAX_ATTEMPTS:
        return "give_up"
    return "diagnose_and_fix"


def build_graph():
    graph = StateGraph(HealState)
    graph.add_node("run_test", node_run_test)
    graph.add_node("snapshot_dom", node_snapshot_dom)
    graph.add_node("diagnose_and_fix", node_diagnose_and_fix)
    graph.add_node("apply_patch", node_apply_patch)
    graph.add_node("verify_fix", node_verify_fix)
    graph.add_node("open_pr", node_open_pr)
    graph.add_node("give_up", node_give_up)

    graph.set_entry_point("run_test")
    graph.add_conditional_edges("run_test", route_after_run_test, {"done": END, "snapshot_dom": "snapshot_dom"})
    graph.add_edge("snapshot_dom", "diagnose_and_fix")
    graph.add_conditional_edges("diagnose_and_fix", route_after_diagnose,
                                 {"apply_patch": "apply_patch", "give_up": "give_up"})
    graph.add_conditional_edges("apply_patch", route_after_apply_patch,
                                 {"verify_fix": "verify_fix", "give_up": "give_up"})
    graph.add_conditional_edges("verify_fix", route_after_verify,
                                 {"open_pr": "open_pr", "diagnose_and_fix": "diagnose_and_fix", "give_up": "give_up"})
    graph.add_edge("open_pr", END)
    graph.add_edge("give_up", END)

    return graph.compile()
