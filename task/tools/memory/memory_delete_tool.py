from typing import Any

from task.tools.base import BaseTool
from task.tools.memory.memory_store import LongTermMemoryStore
from task.tools.models import ToolCallParams


class DeleteMemoryTool(BaseTool):
    """
    Tool for deleting all long-term memories about the user.

    This permanently removes all stored memories from the system.
    Use with caution - this action cannot be undone.
    """

    def __init__(self, memory_store: LongTermMemoryStore):
        self.memory_store = memory_store

    @property
    def name(self) -> str:
        return "delete_all_long_term_memories"

    @property
    def description(self) -> str:
        return """
            Delete ALL stored long-term memories about the user.
            This tool permanently clears the entire memory store and cannot be undone.\n\n
            Use this tool ONLY when the user explicitly requests to forget everything, 
            reset memory, or remove all previously stored information. 
            Do NOT use this tool for deleting a single memory or correcting a specific fact.\n\n
            If there is any ambiguity or partial intent, do NOT call this tool.
        """

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        }

    async def _execute(self, tool_call_params: ToolCallParams) -> str:
        result = await self.memory_store.delete_all_memories(api_key=tool_call_params.api_key)
        tool_call_params.stage.append_content(result)
        return result