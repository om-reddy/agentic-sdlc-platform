"""The file tools. Each is bound to one run's project copy, and works only until the run ends.

Holding the object is what grants access: ``list_files`` and ``read_file`` are given a
``ProjectFiles``, which can't write. Only ``write_file`` needs a ``ProjectWriter``.
"""

from pydantic import Field

from agentic_sdlc.tools.base import Tool, ToolArguments, ToolSet
from agentic_sdlc.workspace import ProjectFiles
from agentic_sdlc.workspace.files import ProjectWriter


# The comments below are not docstrings: Pydantic would add a docstring to the schema that is sent
# to the model.
class ListFilesArguments(ToolArguments):
    # What list_files accepts.
    path: str = Field(
        default=".",
        description="Folder to list, relative to the project root. '.' is the root itself.",
    )


class ReadFileArguments(ToolArguments):
    # What read_file accepts.
    path: str = Field(
        description="File to read, relative to the project root, such as docs/product.md."
    )


class WriteFileArguments(ToolArguments):
    # What write_file accepts.
    path: str = Field(
        description="File to write, relative to the project root. Its folder must already exist."
    )
    content: str = Field(description="The complete new content of the file.")


def list_files(files: ProjectFiles) -> Tool[ListFilesArguments]:
    """The tool that lists a folder and everything below it."""

    def run(arguments: ListFilesArguments) -> str:
        return files.list_files(arguments.path).model_dump_json()

    return Tool(
        name="list_files",
        description=(
            "List the files in a project folder and its subfolders, with their sizes in bytes. "
            "'truncated' is true if there are more files than shown."
        ),
        arguments=ListFilesArguments,
        run=run,
    )


def read_file(files: ProjectFiles) -> Tool[ReadFileArguments]:
    """The tool that reads one whole text file."""

    def run(arguments: ReadFileArguments) -> str:
        return files.read_text(arguments.path)

    return Tool(
        name="read_file",
        description="Read one whole text file of the project.",
        arguments=ReadFileArguments,
        run=run,
    )


def write_file(writer: ProjectWriter) -> Tool[WriteFileArguments]:
    """The tool that creates or replaces one text file. **Not granted to any agent.**

    ADR-0009 requires a further ADR before an agent may write.
    """

    def run(arguments: WriteFileArguments) -> str:
        size = writer.write_text(arguments.path, arguments.content)
        return f"The file was written ({size} bytes)."

    return Tool(
        name="write_file",
        description="Create a text file in an existing project folder, or replace its content.",
        arguments=WriteFileArguments,
        run=run,
    )


def read_only_tools(files: ProjectFiles) -> ToolSet:
    """The set for agents that only need to look at the project: list and read, nothing else."""
    return ToolSet((list_files(files), read_file(files)))
