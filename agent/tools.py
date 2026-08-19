"""Tools the healing agent uses. Kept as plain functions (not framework-
specific tool wrappers) so each one is trivially unit-testable in isolation
from the LLM and from LangGraph.
"""
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import requests
from bs4 import BeautifulSoup


# ---------------------------------------------------------------------------
# 1. Run the test
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    passed: bool
    stdout: str
    stderr: str

    @property
    def error_summary(self) -> str:
        """The most relevant slice of output for diagnosis — pytest's own
        failure summary, not the full (often huge) traceback."""
        combined = self.stdout + "\n" + self.stderr
        marker = "FAILED" if "FAILED" in combined else "Error"
        idx = combined.find(marker)
        return combined[max(0, idx - 200): idx + 1500] if idx != -1 else combined[-1500:]


def run_test(test_path: str, env: dict | None = None) -> RunResult:
    # sys.executable, not "python": the latter resolves via PATH and can pick a
    # different interpreter than the (virtual) environment the agent runs in,
    # which shows up as "No module named pytest".
    child_env = {**os.environ, **(env or {})}
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", test_path, "-v", "--tb=short"],
        capture_output=True,
        text=True,
        env=child_env,
        timeout=60,
    )
    return RunResult(passed=proc.returncode == 0, stdout=proc.stdout, stderr=proc.stderr)


# ---------------------------------------------------------------------------
# 2. Snapshot the live DOM
# ---------------------------------------------------------------------------

@dataclass
class DomElement:
    tag: str
    id: str | None = None
    data_testid: str | None = None
    classes: list[str] = field(default_factory=list)
    text: str = ""

    def as_prompt_line(self) -> str:
        attrs = []
        if self.id:
            attrs.append(f'id="{self.id}"')
        if self.data_testid:
            attrs.append(f'data-testid="{self.data_testid}"')
        if self.classes:
            attrs.append(f'class="{" ".join(self.classes)}"')
        attr_str = " ".join(attrs)
        text = (self.text or "").strip()[:60]
        return f"<{self.tag} {attr_str}>{text}</{self.tag}>".strip()


class TargetUnreachableError(RuntimeError):
    """The app under test isn't serving on the given URL."""


def snapshot_dom(url: str, interesting_tags=("button", "input", "form", "a", "div")) -> list[DomElement]:
    """Fetch the page and extract interactive/labelled elements as candidate
    selectors — a lightweight alternative to a full Playwright DOM dump, and
    works without a browser binary since these demo pages are static HTML.
    For JS-rendered apps, swap this for a Playwright page.content() fetch.
    """
    try:
        resp = requests.get(url, timeout=5)
    except requests.exceptions.RequestException as exc:
        raise TargetUnreachableError(
            f"Could not reach the app under test at {url} ({exc.__class__.__name__}). "
            f"Start the demo server first, e.g.:\n"
            f'  $env:DEMO_APP_PORT="8080"; python demo_app/serve.py'
        ) from exc
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")

    elements = []
    for tag in interesting_tags:
        for el in soup.find_all(tag):
            if not (el.get("id") or el.get("data-testid") or el.get("class")):
                continue
            elements.append(DomElement(
                tag=tag,
                id=el.get("id"),
                data_testid=el.get("data-testid"),
                classes=el.get("class", []),
                text=el.get_text(),
            ))
    return elements


# ---------------------------------------------------------------------------
# 3. Apply a safe, unique patch (mirrors str_replace semantics)
# ---------------------------------------------------------------------------

class PatchError(Exception):
    pass


def apply_patch(file_path: str, old_str: str, new_str: str) -> str:
    """Replace old_str with new_str in file_path. Requires old_str to match
    EXACTLY ONCE — refuses to guess. This is the single most important
    safety property of the whole agent: it can never make a sweeping,
    unreviewable change, only a specific, localized, auditable one.

    Returns a unified-diff-style string of the change for the PR description.
    """
    path = Path(file_path)
    original = path.read_text()

    count = original.count(old_str)
    if count == 0:
        raise PatchError(f"old_str not found in {file_path} — cannot patch blindly.")
    if count > 1:
        raise PatchError(f"old_str matches {count} times in {file_path} — ambiguous, refusing to patch.")

    updated = original.replace(old_str, new_str)
    path.write_text(updated)

    return f"--- a/{file_path}\n+++ b/{file_path}\n- {old_str}\n+ {new_str}"


# ---------------------------------------------------------------------------
# 4. Git operations
# ---------------------------------------------------------------------------

class NothingToCommitError(RuntimeError):
    """git had no staged changes — the fix is already committed."""


def run_git(*args: str, cwd: str = ".") -> str:
    proc = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        # git reports "nothing to commit" on stdout, not stderr — without this
        # fallback such failures surface as a blank, undiagnosable message.
        detail = (proc.stderr.strip() or proc.stdout.strip()
                  or f"exit code {proc.returncode}")
        raise RuntimeError(f"git {' '.join(args)} failed: {detail}")
    return proc.stdout.strip()


def create_fix_branch(branch_name: str, cwd: str = ".") -> None:
    run_git("checkout", "-b", branch_name, cwd=cwd)


def commit_fix(file_path: str, message: str, cwd: str = ".") -> None:
    run_git("add", file_path, cwd=cwd)
    try:
        run_git("commit", "-m", message, cwd=cwd)
    except RuntimeError as exc:
        text = str(exc)
        if "nothing to commit" in text or "no changes added" in text:
            raise NothingToCommitError(text) from exc
        raise


def push_branch(branch_name: str, cwd: str = ".") -> None:
    run_git("push", "-u", "origin", branch_name, cwd=cwd)


# ---------------------------------------------------------------------------
# 5. Open a real GitHub PR
# ---------------------------------------------------------------------------

@dataclass
class PrResult:
    created: bool
    url: str | None = None
    reason: str | None = None


def open_github_pr(
    repo: str,
    token: str | None,
    branch: str,
    base: str,
    title: str,
    body: str,
) -> PrResult:
    """Opens a real PR via the GitHub REST API. If no token/repo is
    configured, returns a dry-run result instead of raising — the agent
    should always be demoable even without GitHub wired up.
    """
    if not token or not repo:
        return PrResult(created=False, reason="No GITHUB_TOKEN/GITHUB_REPO configured — dry run only.")

    resp = requests.post(
        f"https://api.github.com/repos/{repo}/pulls",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        },
        json={"title": title, "head": branch, "base": base, "body": body},
        timeout=15,
    )
    if resp.status_code >= 300:
        return PrResult(created=False, reason=f"GitHub API error {resp.status_code}: {resp.text[:300]}")

    return PrResult(created=True, url=resp.json().get("html_url"))
