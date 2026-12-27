"""Tests for the live database's own rules: constraints, triggers and safe SQLite settings.

Three kinds of rules are tested in different ways, because they live in different places:

- **One record on its own** (``TestSingleRecordRulesAgree``): for the sampled fields, the
  Pydantic models and the database must give the same verdict. Triggers are removed for this.
- **Between records** (``FORBIDDEN``, the foreign keys and unique keys): only the database can
  know them.
- **Over time** (``FORBIDDEN``, the triggers): what may follow the stored state.

Workflow sequencing isn't here on purpose: the database doesn't decide it.
"""

import random
import sqlite3
from collections.abc import Callable
from itertools import product
from pathlib import Path
from typing import Any, NamedTuple

import pytest
from pydantic import ValidationError

from agentic_sdlc.domain.models import (
    AgentEvent,
    AgentRole,
    ApprovalDecision,
    ApprovalOutcome,
    Artifact,
    ArtifactLink,
    AttemptTrigger,
    DomainModel,
    EventType,
    ExecutionMode,
    LinkRelation,
    RunFailureReason,
    RunStatus,
    Stage,
    StageExecution,
    StageStatus,
    WorkflowRun,
)
from agentic_sdlc.domain.transitions import ATTEMPT_TRANSITIONS, RUN_TRANSITIONS
from agentic_sdlc.storage.database import (
    IN_MEMORY,
    IntegritySettingError,
    connect,
    verify_integrity_settings,
)
from agentic_sdlc.storage.schema import TABLES, DatabaseKind, initialize_schema
from agentic_sdlc.storage.triggers import triggers_for
from factories import (
    KILLED,
    NO_USAGE,
    SUCCEEDED,
    T0,
    TIMED_OUT,
    make_feature_request,
    make_live_artifact,
    make_live_attempt,
    make_live_feature_request,
    make_live_run,
)

Conn = sqlite3.Connection
FINISHED_AT = "2026-12-01T09:05:00Z"


def insert(conn: Conn, table: str, row: dict[str, Any], verb: str = "INSERT") -> None:
    # Table and column names come from this file, never from input.
    marks = ", ".join("?" for _ in row)
    conn.execute(f"{verb} INTO {table} ({', '.join(row)}) VALUES ({marks})", tuple(row.values()))


def row(record: DomainModel, **changes: Any) -> dict[str, Any]:
    """A record as its database row, with changes that the model itself might refuse."""
    return {**record.model_dump(mode="json"), **changes}


def add(conn: Conn, record: DomainModel, verb: str = "INSERT", **changes: Any) -> None:
    tables = {WorkflowRun: "workflow_runs", StageExecution: "stage_executions"}
    tables |= {Artifact: "artifacts", ArtifactLink: "artifact_links"}
    insert(conn, tables.get(type(record), "feature_requests"), row(record, **changes), verb)


def change(conn: Conn, table: str, record_id: str, **values: Any) -> None:
    assignments = ", ".join(f"{column} = ?" for column in values)
    conn.execute(f"UPDATE {table} SET {assignments} WHERE id = ?", (*values.values(), record_id))


def without_triggers(conn: Conn) -> None:
    for trigger in triggers_for(ExecutionMode.LIVE):
        conn.execute(f"DROP TRIGGER {trigger.name}")


def as_json(changes: dict[str, Any]) -> dict[str, Any]:
    changed = make_live_attempt(**changes).model_dump(mode="json")
    return {name: changed[name] for name in changes}


def link(child: str, parent: str, feature_request: str = "fr_test") -> ArtifactLink:
    return ArtifactLink(
        child_id=child,
        parent_id=parent,
        feature_request_id=feature_request,
        relation=LinkRelation.DERIVED_FROM,
    )


# ----- Starting points, each one step further ---------------------------------------------


def created(conn: Conn) -> None:
    add(conn, make_live_feature_request())
    add(conn, make_live_run())


def started(conn: Conn) -> None:
    created(conn)
    add(conn, make_live_attempt())


def with_usage(conn: Conn) -> None:
    started(conn)
    change(conn, "stage_executions", "att_1", input_tokens=700)


def with_artifact(conn: Conn) -> None:
    started(conn)
    add(conn, make_live_artifact())


def completed(conn: Conn) -> None:
    with_artifact(conn)
    change(conn, "stage_executions", "att_1", **as_json(SUCCEEDED))


def finished(conn: Conn) -> None:
    completed(conn)
    change(conn, "workflow_runs", "run_live", status="succeeded", finished_at=FINISHED_AT)


def paused(conn: Conn) -> None:
    started(conn)
    change(conn, "stage_executions", "att_1", **as_json(TIMED_OUT))
    change(conn, "workflow_runs", "run_live", status="paused")


def designing(conn: Conn) -> None:
    """The requirements are done, and a design attempt is running."""
    completed(conn)
    add(conn, design_attempt())


def design_attempt(**changes: Any) -> StageExecution:
    data: dict[str, Any] = {"id": "att_2", "stage": Stage.DESIGN, "workspace_id": "2" * 32}
    data["agent_role"] = AgentRole.ARCHITECTURE
    return make_live_attempt(**{**data, **changes})


def second_attempt(**changes: Any) -> StageExecution:
    data: dict[str, Any] = {"id": "att_2", "attempt": 2, "workspace_id": "2" * 32}
    data["trigger_kind"] = AttemptTrigger.RECOVERY
    return make_live_attempt(**{**data, **changes})


def design(**changes: Any) -> Artifact:
    data = {"id": "art_2", "stage": "design", "artifact_type": "design", "execution_id": "att_2"}
    return make_live_artifact(**{**data, **changes})


def designed(conn: Conn) -> None:
    """A design artifact exists, saved without any link."""
    designing(conn)
    add(conn, design())


def other_feature_with_artifact(conn: Conn) -> None:
    """``designing``, plus a second feature request with its own artifact ``art_other``."""
    designing(conn)
    add(conn, make_live_feature_request(id="fr_other"))
    add(conn, make_live_run(id="run_other", feature_request_id="fr_other"))
    add(conn, make_live_attempt(id="att_9", run_id="run_other", workspace_id="9" * 32))
    other = {"id": "art_other", "run_id": "run_other", "execution_id": "att_9"}
    add(conn, make_live_artifact(**other, feature_request_id="fr_other"))


class Forbidden(NamedTuple):
    name: str
    given: Callable[[Conn], None]
    action: Callable[[Conn], object]
    refused_by: str


def sql(statement: str) -> Callable[[Conn], object]:
    return lambda conn: conn.execute(statement)


REPLACE = "INSERT OR REPLACE"
RUN_EXISTS, ATTEMPT_EXISTS = "run already exists", "attempt already exists"
ARTIFACT_EXISTS, LINK_FIXED = "artifact already exists", "parents of an artifact are fixed"
FINAL_ATTEMPT, FINAL_RUN = "a finished attempt never changes", "a finished run never changes"
FIXED_RUN, FIXED_ATTEMPT = "identity and limits", "identity and allowance"
FOREIGN_KEY = "FOREIGN KEY constraint failed"

FORBIDDEN = [
    # Runs and feature requests
    Forbidden("simulated record in a live file", created,
              lambda c: add(c, make_feature_request(id="fr_sim")), "holds only live records"),
    Forbidden("run without a feature request", created,
              lambda c: add(c, make_live_run(id="r2", feature_request_id="none")), FOREIGN_KEY),
    Forbidden("simulated run of a live request", created,
              lambda c: add(c, make_live_run(id="r2"), execution_mode="simulated",
                            estimated_cost_usd=0), FOREIGN_KEY),
    Forbidden("run that starts as succeeded", created,
              lambda c: add(c, make_live_run(id="r2"), status="succeeded",
                            finished_at=FINISHED_AT), "must start as running"),
    Forbidden("higher token budget", created,
              sql("UPDATE workflow_runs SET token_budget = 900000"), FIXED_RUN),
    Forbidden("more attempts", created,
              sql("UPDATE workflow_runs SET max_attempts_per_step = 9"), FIXED_RUN),
    Forbidden("lower output minimum", created,
              sql("UPDATE workflow_runs SET min_output_tokens = 1"), FIXED_RUN),
    Forbidden("another workflow version", created,
              sql("UPDATE workflow_runs SET workflow_version = '2'"), FIXED_RUN),
    Forbidden("live run becomes simulated", created,
              sql("UPDATE workflow_runs SET execution_mode = 'simulated', estimated_cost_usd = 0"),
              FIXED_RUN),
    Forbidden("run finishes while an attempt runs", started,
              sql(f"UPDATE workflow_runs SET status = 'succeeded', finished_at = '{FINISHED_AT}'"),
              "still running"),
    Forbidden("run pauses while an attempt runs", started,
              sql("UPDATE workflow_runs SET status = 'paused'"), "still running"),
    Forbidden("tokens of a finished run", finished,
              sql("UPDATE workflow_runs SET input_tokens = 9"), FINAL_RUN),
    Forbidden("finished run is reopened", finished,
              sql("UPDATE workflow_runs SET status = 'running', finished_at = NULL"),
              f"{FINAL_RUN}|not allowed"),
    Forbidden("run is replaced", finished,
              lambda c: add(c, make_live_run(), REPLACE), RUN_EXISTS),
    Forbidden("run is deleted", created, sql("DELETE FROM workflow_runs"),
              "a live run cannot be deleted"),
    Forbidden("feature request changes", created,
              sql("UPDATE feature_requests SET summary = 'x'"), "feature request never changes"),
    Forbidden("feature request is deleted", lambda c: add(c, make_live_feature_request()),
              sql("DELETE FROM feature_requests"), "cannot be deleted"),
    Forbidden("feature request is replaced", created,
              lambda c: add(c, make_live_feature_request(), REPLACE), "already exists"),
    # Attempts
    Forbidden("attempt of an unknown run", created,
              lambda c: add(c, make_live_attempt(run_id="none")), "in a running run"),
    Forbidden("attempt in a paused run", paused,
              lambda c: add(c, second_attempt()), "in a running run"),
    Forbidden("attempt in a finished run", finished,
              lambda c: add(c, design_attempt()), "in a running run"),
    Forbidden("attempt that starts as succeeded", created,
              lambda c: add(c, make_live_attempt(**SUCCEEDED)), "must start as running"),
    Forbidden("second running attempt", started,
              lambda c: add(c, design_attempt()), "another one is running"),
    Forbidden("workspace used twice", completed,
              lambda c: add(c, design_attempt(workspace_id="1" * 32)), ATTEMPT_EXISTS),
    Forbidden("higher allowance", started,
              sql("UPDATE stage_executions SET allowance_tokens = 200000"), FIXED_ATTEMPT),
    Forbidden("lower allowance", started,
              sql("UPDATE stage_executions SET allowance_tokens = 1"), FIXED_ATTEMPT),
    Forbidden("lower allowance while it ends", started,
              lambda c: change(c, "stage_executions", "att_1", allowance_tokens=1,
                               **{**as_json(KILLED), "charged_tokens": 1}), FIXED_ATTEMPT),
    Forbidden("another workspace", started,
              lambda c: change(c, "stage_executions", "att_1", workspace_id="3" * 32),
              FIXED_ATTEMPT),
    Forbidden("known usage is forgotten", with_usage,
              sql("UPDATE stage_executions SET input_tokens = 699"), "usage never decreases"),
    Forbidden("known usage is erased", with_usage,
              sql("UPDATE stage_executions SET input_tokens = NULL"), "live_attempt_fields"),
    Forbidden("charge of a finished attempt", completed,
              sql("UPDATE stage_executions SET output_tokens = 501, charged_tokens = 1501"),
              FINAL_ATTEMPT),
    Forbidden("model of a finished attempt", completed,
              sql("UPDATE stage_executions SET model = 'other'"), FINAL_ATTEMPT),
    Forbidden("attempt is replaced by ID", started,
              lambda c: add(c, design_attempt(id="att_1"), REPLACE), ATTEMPT_EXISTS),
    Forbidden("attempt is replaced by its number", completed,
              lambda c: add(c, make_live_attempt(id="new", workspace_id="4" * 32), REPLACE),
              ATTEMPT_EXISTS),
    Forbidden("attempt is replaced by its workspace", completed,
              lambda c: add(c, design_attempt(workspace_id="1" * 32), REPLACE), ATTEMPT_EXISTS),
    Forbidden("running attempt is replaced", started,
              lambda c: add(c, design_attempt(), REPLACE), ATTEMPT_EXISTS),
    Forbidden("attempt is deleted", completed,
              sql("DELETE FROM stage_executions"), "cannot be deleted"),
    # Artifacts
    Forbidden("artifact of a finished attempt", completed,
              lambda c: add(c, make_live_artifact(id="a2", artifact_type="design")),
              "needs a running attempt"),
    Forbidden("artifact without a stored attempt", started,
              lambda c: add(c, make_live_artifact(execution_id="none")), "needs a running attempt"),
    Forbidden("artifact of another stage", started,
              lambda c: add(c, make_live_artifact(stage="design")), FOREIGN_KEY),
    Forbidden("artifact of another feature request", other_feature_with_artifact,
              lambda c: add(c, design(feature_request_id="fr_other")), FOREIGN_KEY),
    Forbidden("artifact content changes", completed,
              sql("UPDATE artifacts SET content = 'x'"), "artifact never changes"),
    Forbidden("artifact changes through UPSERT", with_artifact,
              lambda c: c.execute("INSERT INTO artifacts SELECT * FROM artifacts WHERE true "
                                  "ON CONFLICT (id) DO UPDATE SET content = 'x'"),
              ARTIFACT_EXISTS),
    Forbidden("artifact is replaced by ID", with_artifact,
              lambda c: add(c, make_live_artifact(content="x"), REPLACE), ARTIFACT_EXISTS),
    Forbidden("artifact is replaced by version", designing,
              lambda c: add(c, design(artifact_type="requirements"), REPLACE), ARTIFACT_EXISTS),
    Forbidden("artifact is replaced by attempt", with_artifact,
              lambda c: add(c, make_live_artifact(id="a2", content_version=2), REPLACE),
              ARTIFACT_EXISTS),
    Forbidden("artifact is deleted", completed,
              sql("DELETE FROM artifacts"), "cannot be deleted"),
    # Links
    Forbidden("parent added after the child exists", designed,
              lambda c: add(c, link("art_2", "art_1")), LINK_FIXED),
    Forbidden("link to a missing parent", designing,
              lambda c: add(c, link("art_2", "none")), "parent must already exist"),
    Forbidden("link to another feature request", other_feature_with_artifact,
              lambda c: add(c, link("art_2", "art_other")), "in the same feature request"),
    Forbidden("link to itself", designing,
              lambda c: add(c, link("art_2", "x"), parent_id="art_2"), "parent must already exist"),
]  # fmt: skip


def dump(conn: Conn) -> list[list[tuple[Any, ...]]]:
    return [[tuple(r) for r in conn.execute(f"SELECT * FROM {table}")] for table in TABLES]


@pytest.mark.parametrize("case", FORBIDDEN, ids=lambda case: case.name)
def test_forbidden_change_is_refused_by_the_right_rule(live_conn: Conn, case: Forbidden) -> None:
    case.given(live_conn)
    live_conn.commit()
    before = dump(live_conn)
    with pytest.raises(sqlite3.IntegrityError, match=case.refused_by):
        case.action(live_conn)
    live_conn.commit()  # even if a caller ignored the error, nothing was changed
    assert dump(live_conn) == before


OTHER_VALUES: dict[str, dict[str, Any]] = {
    "workflow_runs": {
        "id": "run_x",
        "feature_request_id": "fr_x",
        "execution_mode": "simulated",
        "started_at": FINISHED_AT,
        "workflow_version": "2",
        "max_attempts_per_step": 4,
        "token_budget": 200_001,
        "min_output_tokens": 1_999,
    },
    "stage_executions": {
        "id": "att_x",
        "run_id": "run_x",
        "stage": "design",
        "agent_role": "coding_agent",
        "execution_mode": "simulated",
        "attempt": 2,
        "started_at": FINISHED_AT,
        "trigger_kind": "rework",
        "workspace_id": "3" * 32,
        "prompt_version": "other",
        "allowance_tokens": 100_001,
    },
}


@pytest.mark.parametrize(
    ("table", "column"),
    [(table, column) for table in OTHER_VALUES for column in OTHER_VALUES[table]],
)
def test_each_fixed_field_is_refused_by_its_trigger(
    live_conn: Conn, table: str, column: str
) -> None:
    started(live_conn)
    record_id = {"workflow_runs": "run_live", "stage_executions": "att_1"}[table]
    expected = {"workflow_runs": FIXED_RUN, "stage_executions": FIXED_ATTEMPT}[table]
    with pytest.raises(sqlite3.IntegrityError, match=expected):
        change(live_conn, table, record_id, **{column: OTHER_VALUES[table][column]})


class TestTransitionsInSql:
    """The same pairs as in ``test_transitions.py``, tried directly in the database."""

    @pytest.mark.parametrize(("current", "new"), list(product(RunStatus, RunStatus)))
    def test_every_pair_of_run_states(
        self, live_conn: Conn, current: RunStatus, new: RunStatus
    ) -> None:
        created(live_conn)
        # Put the run in its starting state without the rules, then restore them.
        without_triggers(live_conn)
        change(live_conn, "workflow_runs", "run_live", **self.run_state(current))
        for trigger in triggers_for(ExecutionMode.LIVE):
            live_conn.execute(trigger.sql)

        if new in RUN_TRANSITIONS.get(current, ()) or (current is new and not new.is_terminal):
            change(live_conn, "workflow_runs", "run_live", **self.run_state(new))
        else:
            with pytest.raises(sqlite3.IntegrityError, match=r"not allowed|never changes"):
                change(live_conn, "workflow_runs", "run_live", **self.run_state(new))

    @pytest.mark.parametrize("new", list(StageStatus))
    @pytest.mark.parametrize("current", ["running", "succeeded", "failed", "interrupted"])
    def test_every_pair_of_attempt_states(
        self, live_conn: Conn, current: StageStatus, new: StageStatus
    ) -> None:
        current = StageStatus(current)
        started(live_conn)
        if current is not StageStatus.RUNNING:
            change(live_conn, "stage_executions", "att_1", **self.attempt_state(current))

        allowed = new in ATTEMPT_TRANSITIONS.get(current, ())
        if allowed or current is new is StageStatus.RUNNING:
            change(live_conn, "stage_executions", "att_1", **self.attempt_state(new))
        else:
            with pytest.raises(sqlite3.IntegrityError, match=r"never changes|CHECK"):
                change(live_conn, "stage_executions", "att_1", **self.attempt_state(new))

    @staticmethod
    def run_state(status: RunStatus) -> dict[str, Any]:
        reason = RunFailureReason.BUDGET_EXHAUSTED.value if status is RunStatus.FAILED else None
        finish = FINISHED_AT if status.is_terminal else None
        return {"status": status.value, "finished_at": finish, "failure_reason": reason}

    @staticmethod
    def attempt_state(status: StageStatus) -> dict[str, Any]:
        endings = {StageStatus.SUCCEEDED: SUCCEEDED, StageStatus.FAILED: TIMED_OUT}
        endings[StageStatus.INTERRUPTED] = KILLED
        return as_json(endings[status]) if status in endings else {"status": status.value}


class TestNormalPaths:
    def test_success(self, live_conn: Conn) -> None:
        finished(live_conn)
        live_conn.commit()

    def test_pause_resume_crash_and_failure(self, live_conn: Conn) -> None:
        paused(live_conn)
        change(live_conn, "workflow_runs", "run_live", status="running")
        add(live_conn, second_attempt())
        change(live_conn, "stage_executions", "att_2", **as_json(KILLED))
        failed = {"status": "failed", "failure_reason": "budget_exhausted"}
        change(live_conn, "workflow_runs", "run_live", finished_at=FINISHED_AT, **failed)
        charged = live_conn.execute("SELECT SUM(charged_tokens) FROM stage_executions")
        assert charged.fetchone()[0] == 110_500

    def test_the_database_does_not_decide_that_a_workflow_is_complete(
        self, live_conn: Conn
    ) -> None:
        # The change is legal although no step has run. Only the orchestrator knows the steps,
        # so it must never read "allowed by the database" as "the workflow is complete".
        created(live_conn)
        change(live_conn, "workflow_runs", "run_live", status="succeeded", finished_at=FINISHED_AT)


class TestLineage:
    def test_link_is_saved_before_its_child(self, live_conn: Conn) -> None:
        designing(live_conn)
        add(live_conn, link("art_2", "art_1"))
        add(live_conn, design())
        live_conn.commit()

    def test_commit_without_the_child_is_refused(self, live_conn: Conn) -> None:
        designing(live_conn)
        live_conn.commit()
        add(live_conn, link("art_2", "art_1"))
        with pytest.raises(sqlite3.IntegrityError, match=FOREIGN_KEY):
            live_conn.commit()
        assert live_conn.in_transaction  # the caller must roll back
        live_conn.rollback()
        assert live_conn.execute("SELECT COUNT(*) FROM artifact_links").fetchone()[0] == 0

    def test_child_must_belong_to_the_links_feature_request(self, live_conn: Conn) -> None:
        other_feature_with_artifact(live_conn)
        live_conn.commit()
        add(live_conn, link("art_2", "art_other", "fr_other"))  # the parent matches
        add(live_conn, design())  # but the child belongs to fr_test
        with pytest.raises(sqlite3.IntegrityError, match=FOREIGN_KEY):
            live_conn.commit()

    @pytest.mark.parametrize("verb", ["INSERT", REPLACE, "INSERT OR IGNORE"])
    def test_same_link_twice_is_refused(self, live_conn: Conn, verb: str) -> None:
        designing(live_conn)
        add(live_conn, link("art_2", "art_1"))
        with pytest.raises(sqlite3.IntegrityError, match=LINK_FIXED):
            add(live_conn, link("art_2", "art_1"), verb)

    @pytest.mark.parametrize(
        ("statement", "message"),
        [
            ("UPDATE artifact_links SET relation = 'supersedes'", "a link never changes"),
            ("DELETE FROM artifact_links", "a link cannot be deleted"),
        ],
    )
    def test_links_are_final(self, live_conn: Conn, statement: str, message: str) -> None:
        self.test_link_is_saved_before_its_child(live_conn)
        with pytest.raises(sqlite3.IntegrityError, match=message):
            live_conn.execute(statement)

    @pytest.mark.parametrize("setting", ["defer_foreign_keys = ON", "foreign_keys = OFF"])
    def test_cycle_is_refused_even_with_weaker_settings(
        self, live_conn: Conn, setting: str
    ) -> None:
        designing(live_conn)
        live_conn.commit()
        live_conn.execute(f"PRAGMA {setting}")
        with pytest.raises(sqlite3.IntegrityError, match="parent must already exist"):
            add(live_conn, link("a", "b"))  # b -> a would close the loop


class TestConstraintsWithoutTriggers:
    """Second layer: these rules must hold on their own, not only behind a trigger."""

    @pytest.mark.parametrize(
        ("parent", "message"), [("art_2", "link_not_to_itself"), ("none", FOREIGN_KEY)]
    )
    def test_link_ends(self, live_conn: Conn, parent: str, message: str) -> None:
        designing(live_conn)
        without_triggers(live_conn)
        # The parent is checked at once; only the child may still be missing until the commit.
        with pytest.raises(sqlite3.IntegrityError, match=message):
            add(live_conn, link("art_2", "x"), parent_id=parent)


PROTECTED = sorted(set(TABLES) - {"agent_events", "approval_decisions"})


class TestReplaceProtection:
    @pytest.mark.parametrize("table", PROTECTED)
    def test_protected_tables_have_no_hidden_row_number(self, live_conn: Conn, table: str) -> None:
        with pytest.raises(sqlite3.OperationalError, match="no such column: rowid"):
            live_conn.execute(f"SELECT rowid FROM {table}")

    def test_every_unique_key_of_a_protected_table_is_guarded(self, live_conn: Conn) -> None:
        # A new unique key would open a new way to replace a row, so this list must be extended
        # together with the "no_overwrite" triggers and the REPLACE cases above.
        keys = {
            table: {
                tuple(c["name"] for c in live_conn.execute(f"PRAGMA index_info({index['name']})"))
                for index in live_conn.execute(f"PRAGMA index_list({table})")
                if index["unique"]
            }
            for table in ("workflow_runs", "stage_executions", "artifacts", "artifact_links")
        }
        assert keys == {
            "workflow_runs": {
                ("id",), ("id", "execution_mode"), ("id", "feature_request_id"),
            },
            "stage_executions": {
                ("id",), ("workspace_id",), ("run_id", "stage", "attempt"),
                ("id", "run_id", "stage"), ("run_id",),
            },
            "artifacts": {
                ("id",), ("id", "feature_request_id"), ("execution_id", "artifact_type"),
                ("feature_request_id", "artifact_type", "content_version"),
            },
            "artifact_links": {("child_id", "parent_id", "relation")},
        }  # fmt: skip


class TestConnectionSettings:
    def test_connections_check_references(self, tmp_path: Path) -> None:
        path = tmp_path / "x.sqlite3"
        for read_only in (False, True):
            conn = connect(path, read_only=read_only)
            assert conn.execute("PRAGMA foreign_keys").fetchone()[0] == 1
            verify_integrity_settings(conn)
            if not read_only:
                conn.execute("CREATE TABLE t (a)")  # creates the file for the second round
            conn.close()

    @pytest.mark.parametrize(
        "setting", ["foreign_keys = OFF", "defer_foreign_keys = ON", "ignore_check_constraints = 1"]
    )
    def test_weaker_setting_is_detected(self, setting: str) -> None:
        conn = connect(IN_MEMORY)
        conn.isolation_level = None  # Python starts no transaction by itself
        if setting.startswith("defer"):
            conn.execute("BEGIN")  # this setting lasts only until the transaction ends
        conn.execute(f"PRAGMA {setting}")
        with pytest.raises(IntegritySettingError, match=setting.split()[0]):
            verify_integrity_settings(conn)
        conn.close()

    def test_turning_foreign_keys_on_too_late_is_detected(self) -> None:
        # SQLite silently ignores this PRAGMA inside a transaction.
        conn = sqlite3.connect(IN_MEMORY)
        conn.execute("PRAGMA foreign_keys = OFF")
        conn.execute("BEGIN")
        conn.execute("PRAGMA foreign_keys = ON")
        with pytest.raises(IntegritySettingError, match="foreign_keys must be 1"):
            verify_integrity_settings(conn)
        conn.close()

    @pytest.mark.parametrize("read_only", [False, True])
    @pytest.mark.parametrize("fails_at", ["row_factory", "PRAGMA foreign_keys = ON", "read back"])
    def test_connection_is_closed_if_its_setup_fails(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fails_at: str, read_only: bool
    ) -> None:
        opened: list[sqlite3.Connection] = []
        closed: list[sqlite3.Connection] = []

        class FailingConnection(sqlite3.Connection):
            def __init__(self, *args: Any, **kwargs: Any) -> None:
                super().__init__(*args, **kwargs)
                opened.append(self)

            def __setattr__(self, name: str, value: object) -> None:
                if name == fails_at:
                    raise sqlite3.OperationalError("setup failed")
                super().__setattr__(name, value)

            def execute(self, statement: str, *args: Any) -> sqlite3.Cursor:
                if statement == fails_at or (fails_at == "read back" and "=" not in statement):
                    raise sqlite3.OperationalError("setup failed")
                return super().execute(statement, *args)

            def close(self) -> None:
                closed.append(self)
                super().close()

        path = tmp_path / "x.sqlite3"
        path.touch()
        real_connect = sqlite3.connect
        monkeypatch.setattr(
            sqlite3, "connect", lambda *a, **k: real_connect(*a, **k, factory=FailingConnection)
        )
        with pytest.raises(sqlite3.OperationalError, match="setup failed"):
            connect(path, read_only=read_only)
        assert len(opened) == 1
        assert closed == opened

    def test_old_sqlite_is_refused_with_a_clear_message(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 36, 0))
        with pytest.raises(RuntimeError, match=r"SQLite 3\.37\.0 or newer is needed"):
            connect(IN_MEMORY)

    def test_schema_is_not_created_without_foreign_keys(self) -> None:
        conn = connect(IN_MEMORY)
        conn.execute("PRAGMA foreign_keys = OFF")
        with pytest.raises(IntegritySettingError):
            initialize_schema(conn, DatabaseKind.LIVE)
        assert conn.execute("SELECT COUNT(*) FROM sqlite_master").fetchone()[0] == 0
        conn.close()


class TestTriggerList:
    def test_every_trigger_says_why_it_exists(self) -> None:
        triggers = triggers_for(ExecutionMode.LIVE)
        assert all(trigger.purpose.endswith(".") for trigger in triggers)
        assert len({trigger.name for trigger in triggers}) == len(triggers)

    def test_every_trigger_is_documented(self) -> None:
        text = Path("docs/architecture.md").read_text(encoding="utf-8")
        missing = [t.name for t in triggers_for(ExecutionMode.LIVE) if f"`{t.name}`" not in text]
        assert not missing


# ----- Models and database give the same verdict ------------------------------------------

_TOKENS = [None, 0, 5, 1_000, -1, 5.5, "abc"]
_UTC = "2026-12-01T09:00:00Z"
RUN_VALUES: dict[str, list[Any]] = {
    "id": ["run_live", ""],
    "status": [s.value for s in RunStatus],
    "execution_mode": ["live", "live", "simulated"],
    "finished_at": [None, FINISHED_AT],
    "estimated_cost_usd": [None, 0.0, 1.5, -1.0, float("inf"), "abc"],
    "updated_at": [_UTC, None, "yesterday"],
    "workflow_version": ["1", None, ""],
    "max_attempts_per_step": [3, 0, None, 2.5],
    "token_budget": [2_000, 1_999, 0, None, 2_000.5],
    "min_output_tokens": [2_000, 0, None],
    "failure_reason": [None, "budget_exhausted", "bad"],
}
ATTEMPT_VALUES: dict[str, list[Any]] = {
    "id": ["att_1", ""],
    "status": [s.value for s in StageStatus],
    "execution_mode": ["live", "live", "simulated"],
    "agent_role": ["requirements_agent", "orchestrator"],
    "attempt": [1, 2, 0, 1.5],
    "started_at": [_UTC, None],
    "finished_at": [None, FINISHED_AT],
    "trigger_kind": ["first", "recovery", "rework", None],
    "workspace_id": ["1" * 32, None, "../x", "A" * 32],
    "prompt_version": ["p", None, ""],
    "model": ["m", None, ""],
    "error_code": [None, "timeout", "Not a code", ""],
    "allowance_tokens": [1_000, 0, None],
    "input_tokens": _TOKENS,
    "output_tokens": _TOKENS,
    "cache_read_input_tokens": [0, 5, None],
    "cache_creation_input_tokens": [0, 5, None],
    "open_reserved_tokens": [None, 0, 5],
    "charged_tokens": [None, 0, 5, 10, 1_000, 1_005],
    "charge_basis": [None, "measured", "conservative", "bad"],
}
ARTIFACT_VALUES: dict[str, list[Any]] = {
    "id": ["art_1", ""],
    "execution_mode": ["live", "live", "simulated"],
    "feature_request_id": ["fr_test", None],
    "execution_id": ["att_1", None],
    "content_version": [1, 0, None, 1.5, "one"],
    "schema_version": ["requirements/1", None, ""],
    "content_sha256": ["a" * 64, "A" * 64, "a" * 63, None],
}


def valid_starts() -> dict[str, list[DomainModel]]:
    endings: list[dict[str, Any]] = [{}, SUCCEEDED, TIMED_OUT, KILLED]
    reason = RunFailureReason.DAMAGED_DATA
    return {
        "workflow_runs": [
            make_live_run(),
            make_live_run(status=RunStatus.PAUSED),
            make_live_run(status=RunStatus.SUCCEEDED, finished_at=FINISHED_AT),
            make_live_run(status=RunStatus.FAILED, finished_at=FINISHED_AT, failure_reason=reason),
        ],
        "stage_executions": [make_live_attempt(**{**NO_USAGE, **ending}) for ending in endings],
        "artifacts": [make_live_artifact()],
    }


class TestSingleRecordRulesAgree:
    """Random single records, starting from valid ones, get the same answer from both.

    Scope: up to three fields of a run, attempt or artifact are changed to values from the lists
    above. This is a sample of those combinations, not a proof that both sides are equivalent.
    ``TestIntendedDifferences`` shows where they differ on purpose.
    """

    @pytest.mark.parametrize(
        ("table", "model", "values"),
        [
            ("workflow_runs", WorkflowRun, RUN_VALUES),
            ("stage_executions", StageExecution, ATTEMPT_VALUES),
            ("artifacts", Artifact, ARTIFACT_VALUES),
        ],
    )
    def test_same_verdict(
        self, live_conn: Conn, table: str, model: type[DomainModel], values: dict[str, list[Any]]
    ) -> None:
        without_triggers(live_conn)
        live_conn.execute("PRAGMA foreign_keys = OFF")  # this is about single records
        rng = random.Random(43)
        starts = valid_starts()[table]
        accepted = 0
        for _ in range(6_000):
            candidate = row(rng.choice(starts))
            for name in rng.sample(list(values), rng.randint(0, min(3, len(values)))):
                candidate[name] = rng.choice(values[name])
            try:
                model.model_validate(candidate)
                by_model = True
            except ValidationError:
                by_model = False
            try:
                insert(live_conn, table, candidate)
                by_database = True
                live_conn.execute(f"DELETE FROM {table}")
            except sqlite3.IntegrityError:
                by_database = False
            assert by_model == by_database, candidate
            accepted += by_model
        assert 500 < accepted < 5_500  # both answers were really tested


RECORDS: dict[str, DomainModel] = {
    "feature_requests": make_live_feature_request(),
    "approval_decisions": ApprovalDecision(
        id="apr_1",
        run_id="run_live",
        stage=Stage.DESIGN,
        outcome=ApprovalOutcome.APPROVED,
        reviewer="Engineering Lead",
        execution_mode=ExecutionMode.LIVE,
        decided_at=T0,
    ),
    "workflow_runs": make_live_run(),
    "stage_executions": make_live_attempt(),
    "agent_events": AgentEvent(
        id="evt_1",
        run_id="run_live",
        stage=Stage.INTAKE,
        agent_role=AgentRole.ORCHESTRATOR,
        event_type=EventType.STARTED,
        message="started",
        execution_mode=ExecutionMode.LIVE,
        occurred_at=T0,
    ),
    "artifacts": make_live_artifact(),
}
NUMBER_COLUMNS = {
    "workflow_runs": (
        "input_tokens output_tokens max_attempts_per_step token_budget min_output_tokens"
    ),
    "stage_executions": (
        "attempt allowance_tokens input_tokens output_tokens cache_read_input_tokens "
        "cache_creation_input_tokens open_reserved_tokens charged_tokens"
    ),
    "agent_events": "input_tokens output_tokens duration_ms",
    "artifacts": "content_version",
}
NUMBER_FIELDS = [(table, name) for table, names in NUMBER_COLUMNS.items() for name in names.split()]


class TestNumericTypes:
    def test_every_integer_column_is_listed(self, live_conn: Conn) -> None:
        found = {
            (table, column["name"])
            for table in TABLES
            for column in live_conn.execute(f"PRAGMA table_info({table})")
            if column["type"] == "INTEGER"
        }
        assert found == set(NUMBER_FIELDS)

    def test_every_table_is_strict(self, live_conn: Conn) -> None:
        strict = {r["name"]: r["strict"] for r in live_conn.execute("PRAGMA table_list")}
        assert all(strict[table] == 1 for table in TABLES)

    @pytest.mark.parametrize("value", [5.5, "5.5", "abc", b"5", float("inf")], ids=repr)
    @pytest.mark.parametrize(("table", "column"), NUMBER_FIELDS)
    def test_direct_sql_cannot_store_anything_but_integers(
        self, live_conn: Conn, table: str, column: str, value: object
    ) -> None:
        without_triggers(live_conn)
        live_conn.execute("PRAGMA foreign_keys = OFF")  # this is about single values
        insert(live_conn, table, row(RECORDS[table]))
        record_id = RECORDS[table].model_dump()["id"]
        with pytest.raises(sqlite3.IntegrityError, match="cannot store .* in INTEGER column"):
            change(live_conn, table, record_id, **{column: value})
        live_conn.execute(f"DELETE FROM {table}")
        with pytest.raises(sqlite3.IntegrityError, match="cannot store .* in INTEGER column"):
            insert(live_conn, table, row(RECORDS[table], **{column: value}))

    @pytest.mark.parametrize("value", [True, False, 5.0, "5", 5.5, "abc"], ids=repr)
    @pytest.mark.parametrize(("table", "column"), NUMBER_FIELDS)
    def test_models_accept_only_integers(self, table: str, column: str, value: object) -> None:
        record = RECORDS[table]
        with pytest.raises(ValidationError) as caught:
            type(record).model_validate({**record.model_dump(), column: value})
        assert [e["type"] for e in caught.value.errors()] == ["int_type"]

    @pytest.mark.parametrize("cost", [float("inf"), float("nan"), -0.01, True, "0.5"], ids=repr)
    def test_models_accept_only_finite_costs(self, cost: object) -> None:
        with pytest.raises(ValidationError, match="estimated_cost_usd"):
            make_live_run(estimated_cost_usd=cost)

    @pytest.mark.parametrize("cost", [float("inf"), -0.01, "abc"], ids=repr)
    def test_direct_sql_cannot_store_an_impossible_cost(
        self, live_conn: Conn, cost: object
    ) -> None:
        created(live_conn)
        with pytest.raises(sqlite3.IntegrityError, match=r"CHECK|cannot store"):
            change(live_conn, "workflow_runs", "run_live", estimated_cost_usd=cost)

    @pytest.mark.parametrize("cost", [0, 0.25, 1.7976931348623157e308])
    def test_possible_costs_are_kept(self, live_conn: Conn, cost: float) -> None:
        created(live_conn)
        change(live_conn, "workflow_runs", "run_live", estimated_cost_usd=cost)
        stored = live_conn.execute("SELECT * FROM workflow_runs").fetchone()
        assert WorkflowRun.model_validate(dict(stored)).estimated_cost_usd == cost


TEXT_RULES = [
    ("feature_requests", "id created_at"),
    ("workflow_runs", "id started_at finished_at updated_at workflow_version"),
    ("stage_executions", "id started_at finished_at prompt_version model"),
    ("agent_events", "id occurred_at"),
    ("approval_decisions", "id decided_at"),
    ("artifacts", "id created_at schema_version"),
]


class TestIdentifiersAndTimes:
    @pytest.mark.parametrize(
        ("table", "column"),
        [(table, name) for table, names in TEXT_RULES for name in names.split()],
    )
    def test_direct_sql_cannot_store_an_empty_or_non_utc_value(
        self, live_conn: Conn, table: str, column: str
    ) -> None:
        without_triggers(live_conn)
        live_conn.execute("PRAGMA foreign_keys = OFF")  # this is about single values
        value = "2026-12-01T11:00:00+02:00" if column.endswith("_at") else ""
        # SQLite names the column's own rule, so another rule can't hide a missing one.
        rule = rf"CHECK constraint failed: {column} (<>|GLOB)"
        with pytest.raises(sqlite3.IntegrityError, match=rule):
            insert(live_conn, table, row(RECORDS[table], **{column: value}))

    def test_every_time_column_is_listed(self, live_conn: Conn) -> None:
        found = {
            (table, column["name"])
            for table in TABLES
            for column in live_conn.execute(f"PRAGMA table_info({table})")
            if column["name"].endswith("_at")
        }
        listed = {(table, name) for table, names in TEXT_RULES for name in names.split()}
        assert found <= listed

    def test_a_simulated_attempt_has_an_error_code_only_if_it_stopped(self, conn: Conn) -> None:
        without_triggers(conn)
        conn.execute("PRAGMA foreign_keys = OFF")
        simulated = {"execution_mode": "simulated", "error_code": "timeout"}
        with pytest.raises(sqlite3.IntegrityError, match="attempt_error_code"):
            insert(conn, "stage_executions", row(make_live_attempt(), **simulated))


class TestReadingBack:
    """Strict numbers must not break the two ways in which records are read."""

    @pytest.mark.parametrize("ending", [{}, SUCCEEDED, TIMED_OUT, KILLED])
    def test_attempts_survive_the_database_and_json(
        self, live_conn: Conn, ending: dict[str, Any]
    ) -> None:
        attempt = make_live_attempt(**ending)
        without_triggers(live_conn)
        created(live_conn)
        add(live_conn, attempt)
        stored = live_conn.execute("SELECT * FROM stage_executions").fetchone()
        assert StageExecution.model_validate(dict(stored)) == attempt
        assert StageExecution.model_validate_json(attempt.model_dump_json()) == attempt

    def test_validation_errors_do_not_show_the_content(self) -> None:
        with pytest.raises(ValidationError) as caught:
            make_live_artifact(content="private idea", content_sha256="private value")
        assert "private" not in str(caught.value)
        assert "private" not in repr(caught.value)


class TestIntendedDifferences:
    """Where the models and the database differ on purpose (see docs/architecture.md)."""

    @pytest.mark.parametrize(
        ("table", "changes"),
        [
            ("feature_requests", {"title": "x" * 201}),
            ("feature_requests", {"summary": ""}),
            ("workflow_runs", {"status": "succeeded", "finished_at": "2020-01-01T00:00:00Z"}),
            ("workflow_runs", {"token_budget": 200_000.0}),
            ("workflow_runs", {"token_budget": "200000"}),
        ],
        ids=["long title", "empty text", "ends before it starts", "whole float", "number as text"],
    )
    def test_only_python_refuses(
        self, live_conn: Conn, table: str, changes: dict[str, Any]
    ) -> None:
        records = {
            "feature_requests": make_live_feature_request(),
            "workflow_runs": make_live_run(),
        }
        candidate = row(records[table], **changes)
        with pytest.raises(ValidationError):
            type(records[table]).model_validate(candidate)
        without_triggers(live_conn)
        live_conn.execute("PRAGMA foreign_keys = OFF")
        insert(live_conn, table, candidate)

    def test_whole_numbers_are_stored_as_integers_whatever_was_sent(self, live_conn: Conn) -> None:
        created(live_conn)
        for sent in (7.0, "7"):
            change(live_conn, "workflow_runs", "run_live", input_tokens=sent)
            stored = live_conn.execute("SELECT input_tokens FROM workflow_runs").fetchone()[0]
            assert (stored, type(stored)) == (7, int)

    @pytest.mark.parametrize(
        "text", ["2026-12-01T11:00:00+02:00", "2026-12-01 09:00:00", "yesterday", ""]
    )
    def test_only_utc_times_are_stored(self, live_conn: Conn, text: str) -> None:
        created(live_conn)
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            change(live_conn, "workflow_runs", "run_live", updated_at=text)

    def test_models_convert_other_time_zones_to_utc(self) -> None:
        run = make_live_run(updated_at="2026-12-01T11:00:00+02:00")
        assert row(run)["updated_at"] == "2026-12-01T09:00:00Z"

    def test_a_number_too_large_for_sqlite_is_refused_and_not_changed(
        self, live_conn: Conn
    ) -> None:
        run = make_live_run(token_budget=2**63)  # Python integers have no upper limit
        add(live_conn, make_live_feature_request())
        with pytest.raises(OverflowError):
            add(live_conn, run)
