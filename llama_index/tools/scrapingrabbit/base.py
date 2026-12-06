"""ScrapingRabbit tool spec: one LlamaIndex FunctionTool per endpoint, built from the SDK's ENDPOINTS list.

A new API endpoint shows up here after `pip install -U scrapingrabbit`; nothing in this package lists endpoints by hand.
"""
import json
from typing import Any, Dict, List, Optional, Type

from llama_index.core.tools import FunctionTool
from llama_index.core.tools.tool_spec.base import BaseToolSpec
from pydantic import BaseModel, Field, create_model
from scrapingrabbit import ENDPOINTS, ScrapingRabbit, ScrapingRabbitError

# Long answers (a full transcript, a big search page) are cut here so one call cannot flood the model's context.
DEFAULT_MAX_CHARS = 60_000
TOOL_PREFIX = "scrapingrabbit_"


def _input_model(endpoint: Dict[str, Any]) -> Type[BaseModel]:
    fields: Dict[str, Any] = {}
    for param in endpoint["params"]:
        if param["required"]:
            fields[param["name"]] = (str, Field(..., description=param["description"]))
        else:
            fields[param["name"]] = (Optional[str], Field(None, description=param["description"]))
    model_name = "".join(part.capitalize() for part in endpoint["name"].split("_")) + "Input"
    return create_model(model_name, **fields)


def _as_text(data: Any, max_chars: int) -> str:
    text = json.dumps(data, ensure_ascii=False)
    if len(text) > max_chars:
        return f"{text[:max_chars]}\n[cut at {max_chars} characters]"
    return text


class ScrapingRabbitToolSpec(BaseToolSpec):
    """Every ScrapingRabbit endpoint as a LlamaIndex tool: `ScrapingRabbitToolSpec().to_tool_list()`.

    Reads SCRAPINGRABBIT_API_KEY unless `api_key` or a configured `client` is given. Pass `include=[...]` (names from
    scrapingrabbit.ENDPOINTS) to give the agent only some endpoints. Refusals are returned as text, not raised.
    """

    spec_functions: List[str] = []  # tools are built from the endpoint list, not from methods

    def __init__(
        self,
        api_key: Optional[str] = None,
        include: Optional[List[str]] = None,
        max_chars: int = DEFAULT_MAX_CHARS,
        client: Optional[Any] = None,
    ) -> None:
        known = {endpoint["name"] for endpoint in ENDPOINTS}
        if include is not None:
            unknown = sorted(set(include) - known)
            if unknown:
                raise ValueError(f"Unknown ScrapingRabbit endpoints: {', '.join(unknown)}. Valid names are in scrapingrabbit.ENDPOINTS.")
        self._client = client or ScrapingRabbit(api_key=api_key)
        self._endpoints = [e for e in ENDPOINTS if include is None or e["name"] in include]
        self._max_chars = max_chars

    def _tool(self, endpoint: Dict[str, Any]) -> FunctionTool:
        method = getattr(self._client, endpoint["name"])

        def run(**kwargs: Any) -> str:
            try:
                data = method(**{name: value for name, value in kwargs.items() if value is not None})
            except ScrapingRabbitError as error:
                return f"{error.code}: {error.message} (failed calls are not charged)"
            return _as_text(data, self._max_chars)

        return FunctionTool.from_defaults(
            fn=run,
            name=TOOL_PREFIX + endpoint["name"],
            description=endpoint["description"],
            fn_schema=_input_model(endpoint),
        )

    def to_tool_list(self, *args: Any, **kwargs: Any) -> List[FunctionTool]:
        return [self._tool(endpoint) for endpoint in self._endpoints]
