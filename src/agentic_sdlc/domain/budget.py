"""Token budget and charge rules of a live run (ADR-0011, section 7, and ADR-0012, section 3).

These are pure functions: they read records and return a result, without a database, a clock or
any other effect. The run store applies them inside its transactions.

The attempts are the only source for budget decisions. A run's own token totals are a summary for
display and are never read here.

"Unknown" is always ``None`` and never 0. A missing number must not look like free usage.
"""

from collections.abc import Sequence

from agentic_sdlc.domain.models import (
    ChargeBasis,
    Count,
    DomainModel,
    ExecutionMode,
    RunFailureReason,
    Stage,
    StageExecution,
    StageStatus,
    WorkflowRun,
)


class TokenCounts(DomainModel):
    """Measured usage in the four categories that the provider reports.

    No field has a default, so a caller can't leave one out by mistake.
    """

    input_tokens: Count
    output_tokens: Count
    cache_read_input_tokens: Count
    cache_creation_input_tokens: Count

    @property
    def total(self) -> int:
        """All tokens, in every category."""
        return (
            self.input_tokens
            + self.output_tokens
            + self.cache_read_input_tokens
            + self.cache_creation_input_tokens
        )


class UsageReport(DomainModel):
    """What the caller knows about an attempt's usage when it ends.

    Both fields are required, so "unknown" must be said explicitly:

    - ``usage``: the final measured usage, or None if it isn't known.
    - ``open_reserved_tokens``: reservations of requests whose usage was never reported. 0 means
      that there are known to be none. None means that nobody knows.

    Open reservations exist only in the memory of the process that runs the attempt. Usage
    recorded during the attempt doesn't include them, so after a crash both fields are None.

    Reporting zero usage and 0 open reservations gives a charge of zero. After an interrupted
    Start, only the process that owns the attempt may do so, and only if it can prove that it sent
    no paid request (ADR-0012, section 2). These functions can't check that.
    """

    usage: TokenCounts | None
    open_reserved_tokens: Count | None


class Charge(DomainModel):
    """The final accounting of an attempt, ready to be stored with it."""

    usage: TokenCounts
    open_reserved_tokens: Count | None
    charged_tokens: Count
    basis: ChargeBasis


def determine_charge(attempt: StageExecution, report: UsageReport) -> Charge:
    """Calculate what a live attempt costs its run's budget.

    Known usage is never lost: each category keeps the higher of the stored and the reported
    number. The report is reliable if both parts are known and no category is below its stored
    usage. A reliable report is charged as it is. Otherwise something is missing or wrong, so the
    charge is also at least the allowance.

    **Recalculating isn't proof of a save.** The same report gives the same charge again for an
    attempt that already has it, which helps to compare an uncertain commit with what is stored.
    An equal charge says nothing about the artifact, its links or the run's state, so the run store
    must compare the complete operation. An attempt that has ended keeps its stored charge: the
    result for a different report must never be written over it.

    Raises:
        ValueError: the attempt isn't live, or it lacks a number that every live attempt must have.
    """
    if attempt.execution_mode is not ExecutionMode.LIVE:
        raise ValueError("only a live attempt can be charged")
    allowance = _required(attempt.allowance_tokens, "allowance_tokens")
    reported, open_reserved = report.usage, report.open_reserved_tokens
    known = _highest(stored_usage(attempt), reported)
    never_dropped = known == reported  # every reported number is at least the stored one

    if never_dropped and open_reserved is not None:
        return Charge(
            usage=known,
            open_reserved_tokens=open_reserved,
            charged_tokens=known.total + open_reserved,
            basis=ChargeBasis.MEASURED if open_reserved == 0 else ChargeBasis.CONSERVATIVE,
        )

    known_total = known.total + (open_reserved or 0)
    if reported is not None and not never_dropped and open_reserved == 0:
        open_reserved = None  # the report is wrong about usage, so its "none" isn't proof either
    return Charge(
        usage=known,
        open_reserved_tokens=open_reserved,
        charged_tokens=max(allowance, known_total),
        basis=ChargeBasis.CONSERVATIVE,
    )


def tokens_left(run: WorkflowRun, attempts: Sequence[StageExecution]) -> int:
    """The part of the run's budget that isn't used or reserved yet. Never below 0.

    Args:
        run: a live run.
        attempts: all attempts of this run. A missing one would make the result too high.

    Raises:
        ValueError: the run isn't live, an attempt doesn't belong to it, or a record lacks a number
            that every live record must have.
    """
    _check_records(run, attempts)
    budget = _required(run.token_budget, "token_budget")
    return max(0, budget - sum(_counted_tokens(attempt) for attempt in attempts))


def refusal_reason(
    run: WorkflowRun, attempts: Sequence[StageExecution], stage: Stage
) -> RunFailureReason | None:
    """Why the run's limits allow no further attempt at ``stage``, or None if they allow one.

    This covers only the attempt limit and the budget. It doesn't say that an attempt makes sense:
    the step may have succeeded already, or the run may have finished.

    The arguments and errors are those of ``tokens_left``.
    """
    left = tokens_left(run, attempts)
    max_attempts = _required(run.max_attempts_per_step, "max_attempts_per_step")
    min_output = _required(run.min_output_tokens, "min_output_tokens")
    if sum(attempt.stage is stage for attempt in attempts) >= max_attempts:
        return RunFailureReason.ATTEMPTS_EXHAUSTED
    if left < min_output:
        return RunFailureReason.BUDGET_EXHAUSTED
    return None


def failure_after_stop(
    run: WorkflowRun,
    earlier: Sequence[StageExecution],
    stopped: StageExecution,
    *,
    token_limit_reached: bool,
) -> RunFailureReason | None:
    """Why a run fails now that an attempt failed or was interrupted, or None if it can continue.

    Args:
        run: a live run.
        earlier: all attempts of the run that started before ``stopped``, without ``stopped``. A
            gap in the numbers of the same step is noticed. A missing attempt at another step
            can't be, and would make the budget look larger.
        stopped: the attempt that failed or was interrupted, with its final charge.
        token_limit_reached: the attempt ended because its own token limit was used up. If it had
            been given everything that was left, another attempt couldn't have more, so the run
            fails even if a part of the budget was never used.

    Raises:
        ValueError: ``stopped`` hasn't ended in that way or has no charge, ``earlier`` isn't what it
            must be, or for the reasons of ``tokens_left``.
    """
    if stopped.status not in (StageStatus.FAILED, StageStatus.INTERRUPTED):
        raise ValueError(f"a {stopped.status} attempt was not stopped")
    if any(attempt.id == stopped.id for attempt in earlier):
        raise ValueError("the stopped attempt must not be among the earlier ones")
    same_step = sorted(attempt.attempt for attempt in earlier if attempt.stage is stopped.stage)
    if same_step != list(range(1, stopped.attempt)):
        raise ValueError("the earlier attempts of the stopped step are not complete")
    reason = refusal_reason(run, (*earlier, stopped), stopped.stage)
    if reason is None and token_limit_reached:
        allowance = _required(stopped.allowance_tokens, "allowance_tokens")
        if allowance >= tokens_left(run, earlier):
            return RunFailureReason.BUDGET_EXHAUSTED
    return reason


def failure_after_success(
    run: WorkflowRun, attempts: Sequence[StageExecution], *, last_step: bool
) -> RunFailureReason | None:
    """Why a run fails although its attempt succeeded, or None if it doesn't.

    After the last step, the run is complete, even if it used more than its budget. Otherwise the
    next step needs at least the minimum. Its attempt limit can't be reached yet.

    Args:
        run: a live run.
        attempts: all attempts of this run, including the one that succeeded, with its charge.
        last_step: no step is left.

    The errors are those of ``tokens_left``.
    """
    left = tokens_left(run, attempts)
    min_output = _required(run.min_output_tokens, "min_output_tokens")
    return None if last_step or left >= min_output else RunFailureReason.BUDGET_EXHAUSTED


def _required(value: int | None, name: str) -> int:
    """Return a number that a live record must have, or refuse to calculate without it.

    The models and the database already require these numbers. But ``model_copy`` and
    ``model_construct`` skip validation, and treating a missing number as 0 would make usage free.
    """
    if value is None:
        raise ValueError(f"a live record must have {name}")
    return value


def stored_usage(attempt: StageExecution) -> TokenCounts:
    """The usage that is stored with a live attempt.

    Raises:
        ValueError: the attempt lacks one of the four numbers.
    """
    return TokenCounts(
        input_tokens=_required(attempt.input_tokens, "input_tokens"),
        output_tokens=_required(attempt.output_tokens, "output_tokens"),
        cache_read_input_tokens=_required(
            attempt.cache_read_input_tokens, "cache_read_input_tokens"
        ),
        cache_creation_input_tokens=_required(
            attempt.cache_creation_input_tokens, "cache_creation_input_tokens"
        ),
    )


def _highest(stored: TokenCounts, reported: TokenCounts | None) -> TokenCounts:
    """The higher number in each category, so a rise in one can't hide a drop in another."""
    if reported is None:
        return stored
    return TokenCounts(
        input_tokens=max(stored.input_tokens, reported.input_tokens),
        output_tokens=max(stored.output_tokens, reported.output_tokens),
        cache_read_input_tokens=max(
            stored.cache_read_input_tokens, reported.cache_read_input_tokens
        ),
        cache_creation_input_tokens=max(
            stored.cache_creation_input_tokens, reported.cache_creation_input_tokens
        ),
    )


def _counted_tokens(attempt: StageExecution) -> int:
    """What an attempt takes from the budget: its charge, or its reservation while it runs."""
    if attempt.status is not StageStatus.RUNNING:
        return _required(attempt.charged_tokens, "charged_tokens")
    allowance = _required(attempt.allowance_tokens, "allowance_tokens")
    return max(allowance, stored_usage(attempt).total)


def _check_records(run: WorkflowRun, attempts: Sequence[StageExecution]) -> None:
    if run.execution_mode is not ExecutionMode.LIVE:
        raise ValueError("only a live run has a token budget")
    if any(a.run_id != run.id or a.execution_mode is not ExecutionMode.LIVE for a in attempts):
        raise ValueError("every attempt must be live and belong to the run")
