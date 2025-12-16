import json
from typing import Any

from task.tools.base import BaseTool
from task.tools.memory._models import MemoryData
from task.tools.memory.memory_store import LongTermMemoryStore
from task.tools.models import ToolCallParams


class SearchMemoryTool(BaseTool):
    """
    Tool for searching long-term memories about the user.

    Performs semantic search over stored memories to find relevant information.
    """

    def __init__(self, memory_store: LongTermMemoryStore):
        self.memory_store = memory_store


    @property
    def name(self) -> str:
        return "search_long_term_memory"

    @property
    def description(self) -> str:
        return """
            Search the user's long-term memory store for relevant information.
            Use this tool when you need to recall previously stored facts about the user,
            such as preferences, personal background, goals, plans, or important context.\n\n
            This tool is especially useful when the user refers to past information implicitly 
            or asks questions that may depend on earlier conversations.\n\n
            Do NOT use this tool to answer general knowledge questions or to infer new facts. 
            If no relevant memories are expected, avoid calling this tool.
        """

    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "The search query. Can be a natural language question or a set of "
                        "keywords used to find relevant memories."
                    ),
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of the most relevant memories to return.",
                    "minimum": 1,
                    "maximum": 20,
                    "default": 5,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        }


    async def _execute(self, tool_call_params: ToolCallParams) -> str:
        args = json.loads(tool_call_params.tool_call.function.arguments)
        query: str = args["query"]
        top_k: int = args.get("top_k", 5)

        results: list[MemoryData] = await self.memory_store.search_memories(
            api_key=tool_call_params.api_key,
            query=query,
            top_k=top_k,
        )

        if not results:
            final_result="No memories found."
        else:
            lines: list[str] = []
            for idx, memory in enumerate(results):
                lines.append(f"**{idx}. {memory.content}**")
                lines.append(f"- Category: `{memory.category}`")

                if memory.topics:
                    topics_str = ", ".join(f"`{t}`" for t in memory.topics)
                    lines.append(f"- Topics: {topics_str}")

                lines.append("")

            final_result = "\n".join(lines)

        tool_call_params.stage.append_content(final_result)

        return final_result
