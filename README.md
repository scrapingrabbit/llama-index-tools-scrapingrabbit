# llama-index-tools-scrapingrabbit

LlamaIndex tool spec for the [ScrapingRabbit](https://scrapingrabbit.com) web data API: YouTube transcripts and comments, TikTok, Instagram, X, Amazon, Google and SEO data for agents.

- Every API endpoint as a LlamaIndex `FunctionTool`, with typed, described arguments.
- API refusals come back to the agent as text it can act on.
- You pay only for successful calls. Failed calls are free, and so is a 404 (not found). A successful call with an empty result, such as a profile without posts, is charged like any other.
- New accounts get 1,000 free credits and a first key, no card needed: [scrapingrabbit.com/login](https://scrapingrabbit.com/login).

## Install

```bash
pip install llama-index-tools-scrapingrabbit
export SCRAPINGRABBIT_API_KEY=sr_live_...
```

## Use

The agent example also needs a model package: `pip install llama-index-llms-anthropic` and `export ANTHROPIC_API_KEY=...`.

```python
import asyncio

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.anthropic import Anthropic
from llama_index.tools.scrapingrabbit import ScrapingRabbitToolSpec

tools = ScrapingRabbitToolSpec(include=["youtube_transcript", "domain_age_checker"]).to_tool_list()
agent = FunctionAgent(tools=tools, llm=Anthropic(model="claude-sonnet-5-5"))
print(asyncio.run(agent.run("How old is the domain example.com?")))
```

Leave out `include` to get every endpoint. Names come from `scrapingrabbit.ENDPOINTS`:

```python
from scrapingrabbit import ENDPOINTS
print([e["name"] for e in ENDPOINTS])
```

Each tool returns the answer's data as JSON text, cut at 60,000 characters (change with `max_chars=`).

## Also available

[LangChain tools](https://github.com/scrapingrabbit/langchain-scrapingrabbit) · [CrewAI tools](https://github.com/scrapingrabbit/crewai-scrapingrabbit) · [Python client](https://github.com/scrapingrabbit/scrapingrabbit-python) · [Node.js client](https://github.com/scrapingrabbit/scrapingrabbit-node) · [MCP server](https://github.com/scrapingrabbit/scrapingrabbit-mcp)

## Develop

```bash
pip install -e .
python -m unittest discover -s tests   # runs the tools against a local fake API
```

## License

MIT
