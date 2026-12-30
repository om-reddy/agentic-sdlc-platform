"""The requirements step: runs ``RequirementsAgent`` for one attempt of a workflow.

It connects what the engine must not know: the agent, its model client, its limits and its
workspace. What happens to the run is decided by the engine alone.

- **Preparing costs nothing.** It uses neither the client nor the disk.
- **The step owns the ledger.** So the usage is known however the agent ends.
- **The workspace stays open until** ``clean_up``. The engine calls that after saving, so a problem
  while files are deleted can't cost a result that was already paid for.
- **Only its own folder is deleted:** one that this attempt created, or one that proves that it
  was created for the ID of an abandoned attempt.
"""

from contextlib import ExitStack

from agentic_sdlc.agents import (
    AgentInputError,
    AgentLimitError,
    AgentOutputError,
    ModelOptions,
    RequirementsAgent,
    RunEvent,
    RunLimit,
    RunLimits,
    RunObserver,
    TokenLedger,
)
from agentic_sdlc.agents.requirements import PROMPT_VERSION, validate_idea
from agentic_sdlc.domain.budget import TokenCounts, UsageReport
from agentic_sdlc.llm.client import LLMClient
from agentic_sdlc.llm.errors import (
    LLMAuthenticationError,
    LLMConfigurationError,
    LLMConnectionError,
    LLMError,
    LLMModelNotFoundError,
    LLMOutputTruncatedError,
    LLMRateLimitError,
    LLMRefusalError,
    LLMRequestError,
    LLMResponseError,
    LLMServiceError,
    LLMTimeoutError,
    LLMTransientError,
)
from agentic_sdlc.orchestration.step import StepContext, StepFailure, StepOutput
from agentic_sdlc.tools import read_only_tools
from agentic_sdlc.workspace import (
    RunWorkspace,
    WorkspaceExistsError,
    WorkspaceManager,
    WorkspaceRemovalError,
    WorkspaceSetupError,
)

ARTIFACT_TITLE = "Requirements"
"""Fixed, because titles are shown in lists. The idea is only in the feature request."""

ERROR_CODES: dict[type[Exception], str] = {
    AgentInputError: "invalid_input",
    AgentOutputError: "invalid_output",
    WorkspaceExistsError: "workspace_exists",
    WorkspaceSetupError: "workspace_error",
    LLMError: "llm_error",
    LLMConfigurationError: "llm_configuration",
    LLMAuthenticationError: "llm_authentication",
    LLMRequestError: "llm_request_rejected",
    LLMModelNotFoundError: "llm_model_not_found",
    LLMTransientError: "llm_unavailable",
    LLMRateLimitError: "llm_rate_limit",
    LLMTimeoutError: "llm_timeout",
    LLMConnectionError: "llm_connection",
    LLMServiceError: "llm_service_error",
    LLMResponseError: "llm_invalid_response",
    LLMRefusalError: "llm_refusal",
    LLMOutputTruncatedError: "llm_output_truncated",
}
"""The saved code for each expected error. ``AgentLimitError`` names its limit instead."""

_EXPECTED: tuple[type[Exception], ...] = (AgentLimitError, *ERROR_CODES)


def _ignore(event: RunEvent) -> None:
    """The default observer."""


class RequirementsStep:
    """Creates one ``RequirementsRun`` for each attempt. Satisfies the engine's ``Step``."""

    def __init__(
        self,
        client: LLMClient,
        options: ModelOptions,
        workspaces: WorkspaceManager,
        *,
        limits: RunLimits | None = None,
        observer: RunObserver = _ignore,
    ) -> None:
        """Keep what every attempt needs. Uses neither the client nor the disk.

        Args:
            client: sends the requests. The caller closes it.
            options: the model and its settings.
            workspaces: creates and removes the attempts' folders.
            limits: the limits of one attempt. The engine can lower the token limit further.
            observer: receives the agent's events, for a log. If it fails, the attempt continues.
        """
        self._client = client
        self._options = options
        self._workspaces = workspaces
        self._limits = limits or RunLimits()
        self._observer = observer
        self._runs: dict[str, RequirementsRun] = {}  # by workspace ID, until cleaned up

    @property
    def prompt_version(self) -> str:
        return PROMPT_VERSION

    @property
    def agent_token_limit(self) -> int:
        return self._limits.max_estimated_tokens

    def prepare(self, context: StepContext) -> "RequirementsRun":
        """Check the idea and set the attempt's token limit.

        Raises:
            StepFailure: the idea breaks a rule of ``validate_idea``.
        """
        tokens = min(self._limits.max_estimated_tokens, context.allowance_tokens)
        run = RequirementsRun(
            self._client,
            self._options,
            self._workspaces,
            RunLimits(**{**self._limits.model_dump(), "max_estimated_tokens": tokens}),
            self._observer,
            idea=context.feature_request.summary,
            workspace_id=context.workspace_id,
        )
        self._runs[context.workspace_id] = run
        try:
            validate_idea(context.feature_request.summary)
        except AgentInputError as error:
            raise _failure(error) from None
        return run

    def clean_up(self, workspace_id: str) -> None:
        """Delete an attempt's folder. Attempts of an earlier process are known only by their ID.

        Raises:
            WorkspaceError: something is still there, or the folder isn't proven to be the
                attempt's. Then it is left alone.
        """
        run = self._runs.pop(workspace_id, None)
        if run is None:
            self._workspaces.remove_run(workspace_id)
        else:
            run.clean_up()


class RequirementsRun:
    """One attempt. Satisfies the engine's ``StepRun``."""

    def __init__(
        self,
        client: LLMClient,
        options: ModelOptions,
        workspaces: WorkspaceManager,
        limits: RunLimits,
        observer: RunObserver,
        *,
        idea: str,
        workspace_id: str,
    ) -> None:
        self._client = client
        self._options = options
        self._workspaces = workspaces
        self._limits = limits
        self._observer = observer
        self._idea = idea
        self._workspace_id = workspace_id
        self._ledger = TokenLedger()
        self._open = ExitStack()  # closes the workspace later than the end of a "with" block
        self._workspace: RunWorkspace | None = None
        self._may_have_folder = False

    def execute(self) -> StepOutput:
        """Create the workspace and run the agent in it.

        Raises:
            StepFailure: an expected error, as its fixed code.
        """
        try:
            self._may_have_folder = True  # before, so that an interruption can't leave it unknown
            self._workspace = self._open.enter_context(
                self._workspaces.create_run(self._workspace_id)
            )
            agent = RequirementsAgent(
                self._client,
                self._options,
                read_only_tools(self._workspace.files),
                limits=self._limits,
                observer=self._observer,
            )
            result = agent.run(self._idea, self._ledger)
        except WorkspaceExistsError as error:
            self._may_have_folder = False  # it belongs to somebody else
            raise _failure(error) from None
        except _EXPECTED as error:
            raise _failure(error) from None
        return StepOutput(result.output, ARTIFACT_TITLE, result.model)

    def usage(self) -> UsageReport:
        """The ledger's numbers, read once so that they fit together."""
        state = self._ledger.state
        return UsageReport(
            usage=TokenCounts(
                input_tokens=state.usage.input_tokens,
                output_tokens=state.usage.output_tokens,
                cache_read_input_tokens=state.usage.cache_read_input_tokens,
                cache_creation_input_tokens=state.usage.cache_creation_input_tokens,
            ),
            open_reserved_tokens=state.open_reserved_tokens,
        )

    def clean_up(self) -> None:
        """Close and delete the workspace, if this attempt may have created one."""
        if not self._may_have_folder:
            return
        self._open.close()
        if self._workspace is None:  # interrupted while it was created
            self._workspaces.remove_run(self._workspace_id)
        elif self._workspace.cleanup_failed:
            raise WorkspaceRemovalError


def _failure(error: Exception) -> StepFailure:
    """The step's error for an agent's, client's or workspace's error, without its text."""
    if isinstance(error, AgentLimitError):
        return StepFailure(
            f"limit_{error.limit.value}", token_limit_reached=error.limit is RunLimit.TOKENS
        )
    # The most specific class counts, as it comes first in the class's own order of ancestors.
    return StepFailure(next(ERROR_CODES[cls] for cls in type(error).__mro__ if cls in ERROR_CODES))
