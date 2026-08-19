"""CLI entrypoint for the self-healing test agent.

Usage:
    python cli.py --test tests/test_checkout.py --url http://localhost:8000 \\
        --repo-dir . --github-repo yourname/self-healing-test-agent
"""
import argparse
import os

from dotenv import load_dotenv

from agent.graph import build_graph
import agent.graph as graph_mod
from agent.models import SimulatedModel
from agent.tools import TargetUnreachableError

load_dotenv()


def main():
    parser = argparse.ArgumentParser(description="Self-healing test agent")
    parser.add_argument("--test", required=True, help="Path to the test file to heal")
    parser.add_argument("--url", default=os.getenv("TARGET_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--repo-dir", default=".")
    parser.add_argument("--github-repo", default=os.getenv("GITHUB_REPO"))
    parser.add_argument("--base-branch", default=os.getenv("GITHUB_BASE_BRANCH", "main"))
    parser.add_argument(
        "--simulate-llm", action="store_true",
        help="Use a scripted stand-in instead of a real LLM call (demo/offline safety net only)."
    )
    args = parser.parse_args()

    if args.simulate_llm:
        print("\n" + "!" * 70)
        print("!  --simulate-llm is ON: diagnosis is SCRIPTED, not a real LLM call.")
        print("!  This is a demo/offline safety net only.")
        print("!" * 70)
        graph_mod.diagnosis_model = lambda: SimulatedModel()

    graph = build_graph()

    print(f"\n🔎 Running {args.test} against {args.url} ...")

    final_state = None
    try:
        for event in graph.stream({
            "test_path": args.test,
            "target_url": args.url,
            "repo_dir": args.repo_dir,
            "github_repo": args.github_repo,
            "github_token": os.getenv("GITHUB_TOKEN"),
            "base_branch": args.base_branch,
            "attempt": 0,
        }):
            for node_name, node_state in event.items():
                _print_step(node_name, node_state)
                final_state = node_state
    except TargetUnreachableError as exc:
        print(f"\n🛑 {exc}\n")
        raise SystemExit(2)

    print("\n" + "=" * 60)
    if final_state and final_state.get("passed") and not final_state.get("status"):
        print("✅ Test already passing — nothing to heal.")
    elif final_state:
        print(final_state.get("status", "Agent finished."))
    print("=" * 60 + "\n")


def _print_step(node_name: str, state: dict):
    labels = {
        "run_test": "▶ run_test",
        "snapshot_dom": "🌐 snapshot_dom",
        "diagnose_and_fix": "🧠 diagnose_and_fix",
        "apply_patch": "✏️  apply_patch",
        "verify_fix": "🔁 verify_fix",
        "open_pr": "🚀 open_pr",
        "give_up": "🛑 give_up",
    }
    print(f"\n{labels.get(node_name, node_name)}")

    if node_name == "run_test" or node_name == "verify_fix":
        print(f"   passed={state.get('passed')}")
        if not state.get("passed"):
            print(f"   error: {state.get('error_summary', '')[:200]}...")
    elif node_name == "snapshot_dom":
        print(f"   found {len(state.get('dom_elements', []))} candidate elements")
    elif node_name == "diagnose_and_fix":
        print(f"   root_cause: {state.get('root_cause')}")
        print(f"   fixable={state.get('fixable')} confidence={state.get('confidence')}")
        if state.get("fixable"):
            print(f"   proposed: '{state.get('old_str')}' -> '{state.get('new_str')}'")
    elif node_name == "apply_patch":
        print(f"   branch: {state.get('branch_name')}")
    elif node_name == "open_pr":
        print(f"   {state.get('status')}")
    elif node_name == "give_up":
        print(f"   {state.get('status')}")


if __name__ == "__main__":
    main()
