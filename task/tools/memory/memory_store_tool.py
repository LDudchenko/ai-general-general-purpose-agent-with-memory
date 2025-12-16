import json
from typing import Any

from task.tools.base import BaseTool
from task.tools.memory.memory_store import LongTermMemoryStore
from task.tools.models import ToolCallParams


class StoreMemoryTool(BaseTool):
    """
    Tool for storing long-term memories about the user.

    The orchestration LLM should extract important, novel facts about the user
    and store them using this tool. Examples:
    - User preferences (likes Python, prefers morning meetings)
    - Personal information (lives in Paris, works at Google)
    - Goals and plans (learning Spanish, traveling to Japan)
    - Important context (has a cat named Mittens)
    """

    def __init__(self, memory_store: LongTermMemoryStore):
        self.memory_store = memory_store

    @property
    def name(self) -> str:
        return "store_long_term_memory"

    @property
    def description(self) -> str:
        return """
            Store a long-term memory about the user.
            Use this tool ONLY for stable, important, and reusable facts about the user
            that are likely to remain relevant across future conversations.
            Examples include preferences, personal background, long-term goals, plans, 
            and important context.\n\n
            Do NOT store temporary states, one-off requests, assumptions, guesses, 
            or information that is uncertain, speculative, or session-specific. 
            Avoid storing sensitive data unless explicitly provided and clearly relevant.
            If the information would still be useful weeks or months later,
            it is a good candidate for this tool.
        """


    @property
    def parameters(self) -> dict[str, Any]:
        return {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": (
                        "The memory content to store. "
                        "Should be a clear, concise, factual statement about the user."
                    ),
                },
                "category": {
                    "type": "string",
                    "description": (
                        "Category of the information, such as 'preferences', "
                        "'personal_info', 'goals', 'plans', or 'context'."
                    ),
                    "default": "general",
                },
                "importance": {
                    "type": "number",
                    "description": (
                        "Importance score between 0 and 1. "
                        "Higher values mean the memory is more important to retain."
                    ),
                    "minimum": 0,
                    "maximum": 1,
                    "default": 0.5,
                },
                "topics": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Related topics or tags for the memory.",
                    "default": [],
                },
            },
            "required": ["content", "category"],
            "additionalProperties": False,
        }

    async def _execute(self, tool_call_params: ToolCallParams) -> str:
        args = json.loads(tool_call_params.tool_call.function.arguments)
        content: str = args["content"]
        category: str = args.get("category")
        importance: float = args.get("importance", 0.5)
        topics: list[str] = args.get("topics", [])


        result = await self.memory_store.add_memory(
                api_key=tool_call_params.api_key,
                content=content,
                importance=importance,
                category=category,
                topics=topics
            )

        tool_call_params.stage.append_content(result)

        return result
