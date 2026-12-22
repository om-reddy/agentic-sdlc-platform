"""``SDLCBaseAgent``: the shared procedure for an agent that makes one LLM request (ADR-0008).

The base class fixes the procedure in ``run()`` (the "template method" pattern): build the
user message, build one request, call the model once, and return an ``AgentResult``. A
specialized agent supplies only what differs: its role, system prompt, prompt version and
how its input becomes a user message.
"""

from abc import ABC, abstractmethod
from typing import final

from pydantic import TypeAdapter

from agentic_sdlc.agents.models import AgentResult, ModelOptions, PromptVersion
from agentic_sdlc.domain.models import AgentRole
from agentic_sdlc.llm.client import LLMClient
from agentic_sdlc.llm.models import LLMMessage, LLMRequest, LLMResponse, MessageRole, SystemText

# Validators for the agent definition, built once. A TypeAdapter applies a type's validation
# rules (here the same Annotated types the models use) to a single value, without a model.
_ROLE: TypeAdapter[AgentRole] = TypeAdapter(AgentRole)
_SYSTEM_PROMPT: TypeAdapter[str] = TypeAdapter(SystemText)
_PROMPT_VERSION: TypeAdapter[str] = TypeAdapter(PromptVersion)


class SDLCBaseAgent(ABC):
    """Base class for agents that turn one input into one result with one LLM request.

    Subclasses implement ``role``, ``system_prompt``, ``prompt_version`` and
    ``build_user_message``. Python refuses to create an instance of a subclass that is
    missing any of them (``TypeError``).

    The agent uses the client it is given but does not own it: the caller creates the
    client and closes it.
    """

    def __init__(self, client: LLMClient, options: ModelOptions) -> None:
        """Store the dependencies and validate the subclass's definition.

        Raises:
            pydantic.ValidationError: the subclass's role, system prompt or prompt version is
                invalid. This is a programming error, so it is reported at construction,
                before any LLM request can be sent.
        """
        self._client = client
        self._options = options
        # Each property is read once here; run() uses only these validated copies.
        self._role = _ROLE.validate_python(self.role)
        self._system_prompt = _SYSTEM_PROMPT.validate_python(self.system_prompt)
        self._prompt_version = _PROMPT_VERSION.validate_python(self.prompt_version)

    @property
    @abstractmethod
    def role(self) -> AgentRole:
        """Which agent this is, recorded on every result."""

    @property
    @abstractmethod
    def system_prompt(self) -> str:
        """The system prompt: not blank, at most ``MAX_SYSTEM_CHARS`` characters."""

    @property
    @abstractmethod
    def prompt_version(self) -> str:
        """A short label for the system prompt's version, such as ``requirements-v1``."""

    @abstractmethod
    def build_user_message(self, task: str) -> str:
        """Validate the input and return the text of the user message.

        Called first in ``run()``, before any LLM request.

        Raises:
            AgentInputError: the input cannot be used. No LLM request is sent.
        """

    @final
    def run(self, task: str) -> AgentResult:
        """Run the agent: exactly one LLM request.

        Subclasses cannot override this method (``@final`` is checked by mypy).

        Raises:
            AgentInputError: from ``build_user_message``; no LLM request is sent.
            LLMError: any failure of the LLM request, unchanged, with its request ID and
                token usage.
        """
        user_message = self.build_user_message(task)
        request = self._build_request(user_message)
        response = self._client.complete(request)
        return self._to_result(response)

    def _build_request(self, user_message: str) -> LLMRequest:
        return LLMRequest(
            model=self._options.model,
            system=self._system_prompt,
            messages=(LLMMessage(role=MessageRole.USER, content=user_message),),
            max_tokens=self._options.max_tokens,
            effort=self._options.effort,
        )

    def _to_result(self, response: LLMResponse) -> AgentResult:
        return AgentResult(
            role=self._role,
            prompt_version=self._prompt_version,
            text=response.text,
            model=response.model,  # the model that answered; may differ from the one requested
            stop_reason=response.stop_reason,
            usage=response.usage,
            request_id=response.request_id,
        )
