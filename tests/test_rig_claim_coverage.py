"""Static-scan coverage check: every ``create_manager(`` call site in ``src/``
is accounted for, by name, as one of three things.

Written for TASKS.md item E.4 (`docs/SubAgent docs/rig_claim_enforcement_scan.md`,
"the enforcement scan"). That spec's dual read (orchestrator + an independent
research subagent, no divergence) found 11 real ``create_manager(`` call sites
under ``src/`` and classified each one. This module re-derives the call-site
list mechanically (so a 12th site added later is not silently missed) and
checks each one against that classification:

* **mock-only** — the call is ``create_manager(mock=True)`` with a literal
  ``True``, so it can never reach real hardware and needs no claim.
* **claimed** — a claim mechanism (``core.rig_session.held_rig_session`` /
  ``claim_rig_session``, or ``run_lock.held_run_lock``) appears, by a textual
  proxy described below, in a position that precedes the real port-open in the
  same code path.
* **exception** — a named, cited list of real gaps nobody is fixing yet (see
  ``KNOWN_GAPS`` below). Empty since 2026-12-03, when the last two closed.

Anything that is none of the three is **unclassified**, and the test fails
loudly on it. That is the one property this file exists to guarantee: a new
``create_manager(`` call added anywhere under ``src/`` that is not mock-only,
not claimed, and not on the (append-only, no-expiry) exception list breaks
this test on the next run.

What this test does **not** prove (mirrors spec §4, "what this is not"):

* It is not a data-flow prover. "Claimed" is decided by a **textual proxy** —
  does a claim-mechanism marker string appear in the enclosing function's
  *code* (and, for two sites, in one named callee's code), and, where a
  ``ClaimCheck`` names ``before`` markers, does it appear *textually earlier*
  than them — not by tracing execution order. "Code" means the source with every
  comment and string literal (docstrings and f-strings included) blanked first
  (``_code_only``, by ``tokenize``), so a marker that is only prose — a comment,
  a docstring example, a message string — never counts, for presence or for
  order; ``test_scan_claim_marker_in_comment_or_string_is_not_claimed`` pins
  that. What still false-positives: a marker that *is* code but never runs on
  the port-opening path — a call in a dead branch, in a nested function nobody
  calls, or a claim textually first whose execution comes later (a callback).
  None of the real sites do this today (checked by hand against the spec's §2
  table), but the proxy is a heuristic, not a proof, and is documented as one
  everywhere it is used below.
* It does not unify the claim mechanisms (``rig_session``'s session-scoped
  lock, ``held_run_lock``, the inline ``run_lock`` in ``WorkflowExecutor.run()``,
  and the campaign-level lock in ``autonomous_wiring.py``) into one. All are
  legitimate today; see spec §1.
* It never imports or instantiates a real driver. This is source inspection
  only — ``ast.parse`` over files on disk — and touches no hardware.
"""

from __future__ import annotations

import ast
import dataclasses
import io
import tokenize
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src" / "softae"

# The exact call-site count the spec's dual read found under src/ (docs/SubAgent
# docs/rig_claim_enforcement_scan.md §2). If the AST scan below finds a different
# number, something about the codebase or the scan itself has changed enough that
# blind trust in either number is wrong -- investigate before trusting this test.
EXPECTED_SITE_COUNT = 14


# ---------------------------------------------------------------------------
# Known-gap exception list. Empty since 2026-12-03
# (docs/SubAgent docs/rig_claim_three_sites_spec.md): its two entries,
# equilibration and campaign `_cmd_run`, both claim before their side effects
# now and are proxied in CLAIM_CHECKS below. The list is kept so a future gap
# is added by name, cited, rather than left unclassified.
# No expiry logic by design -- CLAUDE.md's shared-tree ownership rule treats a
# quietly-fixed note as unauditable; an entry is removed only by someone
# deleting the line once the gap is actually closed.
#
# Keyed by (path relative to src/softae, POSIX separators, enclosing function
# name) rather than line number -- SUBAGENT_RULES.md §2: "locate by symbol,
# never by line number", because anchors drift.
# ---------------------------------------------------------------------------
KNOWN_GAPS: dict[tuple[str, str], str] = {}


# ---------------------------------------------------------------------------
# Mock-only sites: the call is literally create_manager(mock=True), so no
# real port is ever opened on this path and no claim is required.
# ---------------------------------------------------------------------------
MOCK_ONLY_SITES: frozenset[tuple[str, str]] = frozenset(
    {
        ("workflows/__main__.py", "_validate_steps"),
        ("core/dropcast.py", "run_dropcast_sweep"),
        ("core/autonomous_wiring.py", "run_autonomous_campaign"),
    }
)


@dataclasses.dataclass(frozen=True)
class ClaimCheck:
    """A textual proxy for "a claim mechanism precedes the port-open".

    Every marker is matched against code only — comments and string literals
    blanked (``_code_only``) — never against raw source text.

    ``same_function_markers``: substrings that must all appear in the code of
    the function directly enclosing the ``create_manager(`` call.

    ``callee``: optionally, the name of one other function in the same module
    that the enclosing function calls, whose own code must contain
    ``callee_markers``. Used for the two sites where the claim is one hop
    away (a named helper), not inline.

    ``before``: optionally, side-effect markers (a port-open, a store, the
    helper that does them) that must each appear in the function's code,
    and *after* the first appearance of every ``same_function_markers``
    entry. Presence alone is what let ``workflows/__main__.py::main`` pass on
    an executor lock taken after ``connect_all``; order is what the bugs were.
    A ``before`` marker that is absent fails the check: an order that cannot
    be read is not an order that was confirmed.
    """

    same_function_markers: tuple[str, ...]
    callee: str | None = None
    callee_markers: tuple[str, ...] = ()
    before: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Claimed sites: one entry per non-exception, non-mock-only site (11 of the
# 14). Each check is the mechanical proxy used to confirm the spec's §2
# classification still holds -- see the module docstring for what "textual
# proxy" does and does not prove.
# ---------------------------------------------------------------------------
CLAIM_CHECKS: dict[tuple[str, str], ClaimCheck] = {
    # Mechanism #1, inline (2026-12-03): main() peeks foreign_run_lock() and
    # enters held_rig_session() before _run_workflow(), which connects, writes
    # the experiment log and runs. It used to pass here on ("WorkflowExecutor(",
    # ".run(") -- the executor's inline lock, taken after connect_all and the
    # log file; that lock now re-enters this claim.
    ("workflows/__main__.py", "main"): ClaimCheck(
        same_function_markers=("foreign_run_lock(", "held_rig_session("),
        before=("_run_workflow(",),
    ),
    # held_run_lock, inline (since 8f199d8): _cmd_run() peeks
    # foreign_run_lock() and claims with held_run_lock() before the DataStore,
    # the ledgers, the head prompt and connect_all inside the nested _go().
    ("tools/campaign.py", "_cmd_run"): ClaimCheck(
        same_function_markers=("foreign_run_lock(", "held_run_lock("),
        before=("DataStore(", "connect_all("),
    ),
    # Mechanism #1, inline (2026-12-03): _cmd_run() peeks foreign_run_lock()
    # before the prompts and again after them, then enters held_rig_session()
    # before _execute_claimed(), which opens the store, starts the run row and
    # connects. The claim is retitled with the run id once it exists.
    ("tools/equilibration.py", "_cmd_run"): ClaimCheck(
        same_function_markers=("foreign_run_lock(", "held_rig_session("),
        before=("_execute_claimed(",),
    ),
    # Mechanism #1, one hop: run_app() calls _begin_owner_session(), which
    # (in the same module) calls claim_rig_session() before scheduling
    # connect_all via _connect_and_refresh.
    ("gui/app.py", "run_app"): ClaimCheck(
        same_function_markers=("_begin_owner_session(",),
        callee="_begin_owner_session",
        callee_markers=("claim_rig_session(",),
    ),
    # Mechanism #1, inline (operator ruling 2026-12-03): _cmd_run peeks
    # foreign_run_lock() and enters held_rig_session() before it writes the
    # sweep scripts, opens the store, starts the run row or connects; the
    # executor's inline lock re-enters that claim. It used to pass here on the
    # executor's lock alone, which came after all four side effects.
    ("tools/commission_run.py", "_cmd_run"): ClaimCheck(
        same_function_markers=("foreign_run_lock(", "held_rig_session(")
    ),
    # Mechanism #1, one hop: cmd_run() calls the module's _rig_claim() helper,
    # which itself calls held_rig_session().
    ("tools/eis_validate.py", "cmd_run"): ClaimCheck(
        same_function_markers=("_rig_claim(",),
        callee="_rig_claim",
        callee_markers=("held_rig_session(",),
    ),
    # Mechanism #1, inline: run_timing() builds `claim` from held_rig_session()
    # directly and wraps connect_all() in `with claim:`.
    ("tools/eis_timing.py", "run_timing"): ClaimCheck(
        same_function_markers=("held_rig_session(",)
    ),
    # Mechanism #1, inline: _cmd_hold() builds `claim` from held_rig_session()
    # directly before handing off to _run_hold(), which opens the ports.
    ("tools/env_hold.py", "_cmd_hold"): ClaimCheck(
        same_function_markers=("held_rig_session(",)
    ),
    # Mechanism #1, inline (12th site, 2026-12-02): _acquire() peeks
    # foreign_run_lock() and then enters held_rig_session() before it writes the
    # sweep scripts, starts the run row or connects; the executor's inline lock
    # inside _sweep() re-enters that claim rather than taking its own.
    ("tools/board_baseline.py", "_acquire"): ClaimCheck(
        same_function_markers=("foreign_run_lock(", "held_rig_session(")
    ),
    # held_run_lock, inline (13th site, 2026-12-10): the adopt command's
    # _cmd_run() mirrors tools/campaign.py's -- peeks foreign_run_lock() and
    # claims with held_run_lock() before the DataStore and before
    # _adopt_on_rig(), the helper that runs connect_all and the reads.
    ("tools/campaign_adopt.py", "_cmd_run"): ClaimCheck(
        same_function_markers=("foreign_run_lock(", "held_run_lock("),
        before=("DataStore(", "_adopt_on_rig("),
    ),
    # held_run_lock, inline (14th site, 2026-12-14): the hand-cast command's
    # _cmd_rig() (its `measure` and `read` verbs) mirrors the adopt command's --
    # peeks foreign_run_lock() and claims with held_run_lock() before the
    # DataStore and before _on_rig(), the helper that runs connect_all and the work.
    # The one-command chain (`run --campaign`, 2026-12-15) runs through this same
    # site: the claim (as `campaign_handcast_chain:`) precedes its launch too.
    ("tools/campaign_handcast.py", "_cmd_rig"): ClaimCheck(
        same_function_markers=("foreign_run_lock(", "held_run_lock("),
        before=("DataStore(", "_on_rig("),
    ),
}


# ---------------------------------------------------------------------------
# Scanner
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CallSite:
    rel_path: str  # POSIX path relative to src/softae
    line: int
    func_name: str | None
    call_node: ast.Call
    func_source: str  # source text of the enclosing function (or "")
    module_source: str
    tree: ast.Module


def _callee_name(node: ast.Call) -> str | None:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _attach_parents(tree: ast.AST) -> None:
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            child.parent = node  # type: ignore[attr-defined]


def _enclosing_function(node: ast.AST) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    current = getattr(node, "parent", None)
    while current is not None:
        if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return current
        current = getattr(current, "parent", None)
    return None


def _find_function_source(tree: ast.Module, source: str, name: str) -> str | None:
    """First function (any nesting depth) named ``name`` in ``tree``, as source text."""
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return ast.get_source_segment(source, node)
    return None


def discover_call_sites(src_root: Path) -> list[CallSite]:
    """AST-scan every ``.py`` file under ``src_root`` for ``create_manager(`` calls.

    AST (not regex/grep) so that a docstring or comment merely *mentioning*
    ``create_manager(`` -- as ``drivers/factory.py``'s module docstring does,
    three times, and its ``def create_manager(`` definition itself does once
    more -- is never mistaken for an invocation: a string literal's contents
    are not re-parsed as code, and a ``FunctionDef`` is not an ``ast.Call``.
    """
    sites: list[CallSite] = []
    for pyfile in sorted(src_root.rglob("*.py")):
        text = pyfile.read_text(encoding="utf-8")
        try:
            tree = ast.parse(text, filename=str(pyfile))
        except SyntaxError:
            continue
        _attach_parents(tree)
        rel = pyfile.relative_to(src_root).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and _callee_name(node) == "create_manager":
                func_node = _enclosing_function(node)
                func_source = (
                    ast.get_source_segment(text, func_node) if func_node is not None else ""
                ) or ""
                sites.append(
                    CallSite(
                        rel_path=rel,
                        line=node.lineno,
                        func_name=func_node.name if func_node is not None else None,
                        call_node=node,
                        func_source=func_source,
                        module_source=text,
                        tree=tree,
                    )
                )
    return sites


def _is_literal_mock_true(call: ast.Call) -> bool:
    for kw in call.keywords:
        if kw.arg == "mock":
            return isinstance(kw.value, ast.Constant) and kw.value.value is True
    return False


def _code_only(source: str) -> str:
    """*source* with every comment and string literal (docstrings, f-strings) blanked.

    Blanked to spaces of the same extent, so what is left is the code at its own
    offsets. A marker that survives this appears as code, not as prose about code.
    Raises on source that does not tokenize: a scan that cannot read its input must
    not answer as though it had (``SUBAGENT_RULES`` §3.1(a)).
    """
    lines = source.splitlines(keepends=True)
    blank = [list(line) for line in lines]
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type not in (tokenize.COMMENT, tokenize.STRING):
            continue
        (r0, c0), (r1, c1) = tok.start, tok.end
        for row in range(r0 - 1, r1):
            lo = c0 if row == r0 - 1 else 0
            hi = c1 if row == r1 - 1 else len(blank[row])
            for col in range(lo, hi):
                if blank[row][col] not in "\r\n":
                    blank[row][col] = " "
    return "".join("".join(chars) for chars in blank)


def _claims_precede(source: str, check: ClaimCheck) -> bool:
    """Every claim marker's first appearance *in code* precedes every ``before`` marker's.

    An absent marker on either side fails: an order that cannot be read is not an
    order that was confirmed.
    """
    if not check.before:
        return True
    code = _code_only(source)
    claimed = [code.find(marker) for marker in check.same_function_markers]
    side_effects_at = [code.find(marker) for marker in check.before]
    if min(claimed) < 0:
        return False
    return all(at > max(claimed) for at in side_effects_at)


def _claim_check_passes(site: CallSite, check: ClaimCheck) -> bool:
    code = _code_only(site.func_source)
    if not all(marker in code for marker in check.same_function_markers):
        return False
    if not _claims_precede(site.func_source, check):
        return False
    if check.callee is not None:
        callee_source = _find_function_source(site.tree, site.module_source, check.callee)
        if callee_source is None:
            return False
        callee_code = _code_only(callee_source)
        if not all(marker in callee_code for marker in check.callee_markers):
            return False
    return True


def classify_site(
    site: CallSite, gaps: dict[tuple[str, str], str]
) -> tuple[str, str]:
    """Classify one call site. Returns ``(kind, detail)``.

    ``kind`` is one of ``"mock_only"``, ``"exception"``, ``"claimed"``, or
    ``"unclassified"``. ``gaps`` is passed in (rather than read as a module
    global) so a test can classify against an exception list of its choosing.
    """
    key = (site.rel_path, site.func_name or "")

    if key in gaps:
        return "exception", gaps[key]

    if key in MOCK_ONLY_SITES:
        if _is_literal_mock_true(site.call_node):
            return "mock_only", "literal mock=True"
        return (
            "unclassified",
            f"{key} listed as mock-only but call is not literal mock=True "
            f"(line {site.line}) -- baseline assumption broke",
        )

    if key in CLAIM_CHECKS:
        check = CLAIM_CHECKS[key]
        if _claim_check_passes(site, check):
            return "claimed", "claim-mechanism marker(s) found"
        return (
            "unclassified",
            f"{key} listed as claimed but its claim-marker proxy did not match "
            f"(line {site.line}) -- either the code moved or the claim was lost",
        )

    return (
        "unclassified",
        f"{key} (line {site.line}) is not mock-only, not claimed, and not on "
        "the exception list -- a new create_manager( site with no accounted "
        "claim path. See docs/SubAgent docs/rig_claim_enforcement_scan.md.",
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_discovers_exactly_the_known_call_site_count():
    """Guards the scanner itself: if this drifts, investigate before trusting
    either number (task instructions, and CLAUDE.md's "the check that could
    not check" caution) -- a scanner that silently finds fewer sites than
    exist would make every other assertion in this file vacuous.
    """
    sites = discover_call_sites(SRC_ROOT)
    found = sorted((s.rel_path, s.func_name, s.line) for s in sites)
    assert len(sites) == EXPECTED_SITE_COUNT, (
        f"Expected {EXPECTED_SITE_COUNT} create_manager( call sites under "
        f"src/softae (per rig_claim_enforcement_scan.md §2), found "
        f"{len(sites)}: {found}"
    )


def test_every_call_site_is_mock_only_claimed_or_a_named_exception():
    """The check this module exists to provide: no unclassified site.

    Every one of the ``EXPECTED_SITE_COUNT`` sites is either a literal
    ``mock=True`` or has a ``CLAIM_CHECKS`` entry whose proxy holds (a
    ``rig_session`` claim or ``held_run_lock``, inline or one named hop away,
    and textually ahead of any side-effect markers the entry names);
    ``KNOWN_GAPS`` is empty. A new ``create_manager(`` call anywhere under
    ``src/`` that is none of these fails as unclassified. One added to
    ``KNOWN_GAPS`` by name, with its citation, is classified, but it still
    moves the bucket counts pinned below, so the test is edited on purpose.
    """
    sites = discover_call_sites(SRC_ROOT)
    unclassified = []
    kinds: dict[str, int] = {}
    for site in sites:
        kind, detail = classify_site(site, KNOWN_GAPS)
        kinds[kind] = kinds.get(kind, 0) + 1
        if kind == "unclassified":
            unclassified.append(f"{site.rel_path}:{site.func_name} (line {site.line}) -- {detail}")

    assert not unclassified, "Unclassified create_manager( site(s):\n" + "\n".join(unclassified)

    # Pin the known-good baseline shape too (3 mock-only + 11 claimed + 0
    # exception == 14), so a site silently sliding from "claimed" to
    # "mock-only" (or vice versa) -- which would not trip the assertion
    # above -- is still visible as a bucket-count change. `kinds` has no
    # "exception" key when nothing classified as one, hence the .get().
    assert {k: kinds.get(k, 0) for k in ("mock_only", "claimed", "exception")} == {
        "mock_only": 3, "claimed": 11, "exception": 0}, kinds
    assert set(kinds) <= {"mock_only", "claimed", "exception"}, kinds


@pytest.mark.parametrize("gap_key", sorted(KNOWN_GAPS))
def test_each_named_gap_actually_matches_its_site(gap_key: tuple[str, str]):
    """Every KNOWN_GAPS entry corresponds to a real, currently-existing site.

    Catches a stale exception entry (the gap was fixed, or the function was
    renamed) sitting in the list doing nothing -- silent staleness in the
    other direction from the one this file mainly guards against.

    With ``KNOWN_GAPS`` empty the parameter set is empty and pytest reports
    this test as skipped. That skip is expected; the test is kept to guard
    the next entry.
    """
    sites = discover_call_sites(SRC_ROOT)
    site_keys = {(s.rel_path, s.func_name or "") for s in sites}
    assert gap_key in site_keys, (
        f"{gap_key} is in KNOWN_GAPS but no longer matches any discovered "
        f"create_manager( call site -- update or remove the exception entry"
    )


#: The three entries this file's 2026-12-03 revision added or replaced.
THREE_SITES = (
    ("workflows/__main__.py", "main"),
    ("tools/campaign.py", "_cmd_run"),
    ("tools/equilibration.py", "_cmd_run"),
)

#: Those three plus the adopt command (2026-12-10) and the hand-cast command
#: (2026-12-14): every entry with an order proxy.
ORDER_PROXIED_SITES = THREE_SITES + (("tools/campaign_adopt.py", "_cmd_run"),
                                     ("tools/campaign_handcast.py", "_cmd_rig"))


@pytest.mark.parametrize("key", ORDER_PROXIED_SITES)
def test_scan_claimed_site_missing_its_check_falls_through_to_unclassified(
        monkeypatch, key: tuple[str, str]):
    """Positive control: without its entry, each of the three sites is unclassified.

    Replaces the old empty-exception-list control, which became vacuous once
    ``KNOWN_GAPS`` emptied (it would assert ``unclassified == set()`` whatever
    the code did). Removing a site's ``ClaimCheck`` must turn it red, and every
    other site must still classify, so the scan is shown to be reading these
    sites rather than passing them by default.
    """
    monkeypatch.delitem(CLAIM_CHECKS, key)
    kinds = {(s.rel_path, s.func_name or ""): classify_site(s, KNOWN_GAPS)[0]
             for s in discover_call_sites(SRC_ROOT)}

    assert kinds[key] == "unclassified"
    assert {k for k, kind in kinds.items() if kind == "unclassified"} == {key}


def _synthetic_site(source: str) -> CallSite:
    tree = ast.parse(source)
    _attach_parents(tree)
    call = next(n for n in ast.walk(tree)
                if isinstance(n, ast.Call) and _callee_name(n) == "create_manager")
    return CallSite(rel_path="synthetic.py", line=call.lineno, func_name="go",
                    call_node=call, func_source=source, module_source=source,
                    tree=tree)


_CLAIM_FIRST = """\
def go():
    manager = create_manager(mock=False)
    with held_rig_session(manager):
        manager.connect_all()
"""

_CONNECT_FIRST = """\
def go():
    manager = create_manager(mock=False)
    manager.connect_all()
    with held_rig_session(manager):
        pass
"""


def test_scan_claim_marker_after_side_effect_is_not_claimed():
    """Negative control for the order proxy: a claim after the port-open is refused.

    The same two markers in the opposite order is the shape the old workflows
    entry certified. The first assertion proves the proxy can pass, so the
    second is a discrimination rather than a check that refuses everything;
    the third proves an unreadable order is not read as a confirmed one.
    """
    check = ClaimCheck(same_function_markers=("held_rig_session(",),
                       before=("connect_all(",))

    assert _claim_check_passes(_synthetic_site(_CLAIM_FIRST), check)
    assert not _claim_check_passes(_synthetic_site(_CONNECT_FIRST), check)
    absent = dataclasses.replace(check, before=("_never_written(",))
    assert not _claim_check_passes(_synthetic_site(_CLAIM_FIRST), absent)


#: Shapes whose only claim marker is not code, or whose only marker ahead of the
#: side effect is not code. Each passed the raw-text proxy (``str.find``/``in``).
_NOT_CODE = {
    "comment_only": """\
def go():
    manager = create_manager(mock=False)
    # held_rig_session(manager) would go here
    manager.connect_all()
""",
    "string_only": """\
def go():
    manager = create_manager(mock=False)
    note = "held_rig_session(manager) is taken by the caller"
    manager.connect_all()
""",
    "docstring_only": '''\
def go():
    """Wrap in held_rig_session(manager) before connecting."""
    manager = create_manager(mock=False)
    manager.connect_all()
''',
    "comment_ahead_of_late_claim": """\
def go():
    manager = create_manager(mock=False)
    # held_rig_session( is taken below
    manager.connect_all()
    with held_rig_session(manager):
        pass
""",
}


@pytest.mark.parametrize("shape", sorted(_NOT_CODE))
def test_scan_claim_marker_in_comment_or_string_is_not_claimed(shape):
    """Negative controls for F6: a marker in a comment, a string or a docstring is not a
    claim, for the presence check and the order check alike. ``_CLAIM_FIRST`` passing
    the same check is the positive control: the stripping removes text, not code."""
    check = ClaimCheck(same_function_markers=("held_rig_session(",),
                       before=("connect_all(",))
    presence_only = ClaimCheck(same_function_markers=("held_rig_session(",))

    assert _claim_check_passes(_synthetic_site(_CLAIM_FIRST), check)
    assert not _claim_check_passes(_synthetic_site(_NOT_CODE[shape]), check)
    if shape != "comment_ahead_of_late_claim":      # that one does call it, late
        assert not _claim_check_passes(_synthetic_site(_NOT_CODE[shape]), presence_only)


def test_scan_callee_marker_only_in_comment_is_not_claimed():
    """The one-hop check reads the callee through the same stripping."""
    source = """\
def _claim(manager):
    # claim_rig_session(manager) -- not yet
    return None

def go():
    manager = create_manager(mock=False)
    _claim(manager)
    manager.connect_all()
"""
    check = ClaimCheck(same_function_markers=("_claim(",), callee="_claim",
                       callee_markers=("claim_rig_session(",))
    site = _synthetic_site(source)
    real = source.replace("# claim_rig_session(manager) -- not yet",
                          "claim_rig_session(manager)")

    assert not _claim_check_passes(site, check)
    assert _claim_check_passes(_synthetic_site(real), check)


def test_scan_three_sites_claim_before_their_side_effects():
    """Each order-proxied entry carries its proxy, and it holds on the real source."""
    sites = {(s.rel_path, s.func_name or ""): s for s in discover_call_sites(SRC_ROOT)}
    for key in ORDER_PROXIED_SITES:
        assert CLAIM_CHECKS[key].before, f"{key} lost its order proxy"
        assert _claims_precede(sites[key].func_source, CLAIM_CHECKS[key]), key


def test_handcast_chain_runs_through_the_cmd_rig_site_and_adds_none():
    """The chain (single-read spec §2.4) opens the rig only through ``_cmd_rig``'s
    existing site: no ``create_manager(`` in its modules, the count stays 14, and the
    claim precedes the chain's launch in that function."""
    sites = discover_call_sites(SRC_ROOT)
    chain_files = {"core/handcast_chain.py", "tools/campaign_handcast_chain.py"}
    assert not [s for s in sites if s.rel_path in chain_files]
    assert EXPECTED_SITE_COUNT == 14 and len(sites) == EXPECTED_SITE_COUNT
    site = next(s for s in sites if (s.rel_path, s.func_name) ==
                ("tools/campaign_handcast.py", "_cmd_rig"))
    chained = dataclasses.replace(
        CLAIM_CHECKS[("tools/campaign_handcast.py", "_cmd_rig")],
        before=("DataStore(", "chain_cli.launch("))
    assert _claims_precede(site.func_source, chained)
