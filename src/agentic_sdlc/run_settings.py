"""Settings of an ``ask`` run, loaded from environment variables (ADR-0009, section 7).

The limits themselves, with their defaults and ranges, are defined where they are enforced:
``RunLimits`` in the agents package and ``WorkspaceSettings`` in the workspace package. This module
only reads the variables. The model, credentials and tokens per request are ``AnthropicSettings``.

The limits on the project copy, on file reads and on listings have no variable. Three refused paths
and one correction are fixed.
"""

from collections.abc import Mapping
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, ValidationError

from agentic_sdlc.agents import RunLimits
from agentic_sdlc.workspace import WorkspaceSettings

LIMIT_VARIABLES: dict[str, str] = {
    "AGENTIC_SDLC_RUN_MAX_MODEL_REQUESTS": "max_model_requests",
    "AGENTIC_SDLC_RUN_MAX_TOOL_CALLS": "max_tool_calls",
    "AGENTIC_SDLC_RUN_MAX_TOOL_RESULT_BYTES": "max_tool_result_bytes",
    "AGENTIC_SDLC_RUN_MAX_ESTIMATED_TOKENS": "max_estimated_tokens",
    "AGENTIC_SDLC_RUN_MIN_OUTPUT_TOKENS": "min_output_tokens",
    "AGENTIC_SDLC_RUN_MAX_SECONDS": "max_seconds",
}
"""Environment variable name -> ``RunLimits`` field."""

WORKSPACE_VARIABLES: dict[str, str] = {
    "AGENTIC_SDLC_WORKSPACE_RETENTION_DAYS": "retention_days",
}
"""Environment variable name -> ``WorkspaceSettings`` field."""


class RunSettingsError(Exception):
    """A run setting is invalid. The message names the variable, never its value."""


class RunSettings(BaseModel):
    """The validated limits of a run and its workspace."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    limits: RunLimits
    workspace: WorkspaceSettings

    @classmethod
    def from_env(cls, environ: Mapping[str, str], *, request_timeout_seconds: float) -> Self:
        """Build the settings. Unset or empty variables keep their defaults.

        Args:
            environ: the environment variables.
            request_timeout_seconds: the timeout for one request, from ``AnthropicSettings``.

        Raises:
            RunSettingsError: a value is invalid, or no run could succeed with it.
        """
        limits = _load(
            RunLimits, LIMIT_VARIABLES, environ, request_timeout_seconds=request_timeout_seconds
        )
        workspace = _load(WorkspaceSettings, WORKSPACE_VARIABLES, environ)
        if limits.max_estimated_tokens < limits.min_output_tokens:
            raise RunSettingsError(
                "Invalid run settings. AGENTIC_SDLC_RUN_MAX_ESTIMATED_TOKENS must not be smaller "
                "than AGENTIC_SDLC_RUN_MIN_OUTPUT_TOKENS."
            )
        return cls(limits=limits, workspace=workspace)


def _load[ModelT: BaseModel](
    model: type[ModelT], variables: dict[str, str], environ: Mapping[str, str], **fixed: Any
) -> ModelT:
    values = {field: environ[name] for name, field in variables.items() if environ.get(name)}
    try:
        return model.model_validate({**values, **fixed})
    except ValidationError as error:
        # Built from locations and messages only, because Pydantic's text includes the input.
        names = {field: name for name, field in variables.items()}
        problems = [
            f"{names.get(str(detail['loc'][0]), 'setting')}: {detail['msg']}"
            for detail in error.errors(include_input=False, include_url=False)
        ]
    raise RunSettingsError("Invalid run settings. " + "; ".join(problems))
