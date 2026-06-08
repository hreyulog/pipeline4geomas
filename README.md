# pipeline4geomas

Open WebUI research pipeline experiments for GeoMAS-oriented knowledge, web, and GIS workflows.

The repository keeps only the current canonical pipeline files in the working tree. Earlier versions are preserved as individual Git commits, so the history can be used as the version archive.

## Repository Layout

```text
.
|-- README.md
|-- external_pipeline/
|   `-- owui_deep_research_langgraph_pipeline.py
`-- native_pipeline/
    |-- owui_native_deep_research_pipe.py
    |-- dynamic_tool/
    |   `-- owui_native_deep_research_pipe.py
    `-- multiagent/
        |-- openwebui_native_delegate_agent_tools.py
        `-- owui_native_deep_research_multiagent.py
```

## Current Files

- `external_pipeline/owui_deep_research_langgraph_pipeline.py`  
  External Open WebUI Pipeline backed by a LangGraph-style supervisor with KB, web, GIS, and synthesis steps. Current version: `0.1.9-backend-progress`.

- `native_pipeline/owui_native_deep_research_pipe.py`  
  Native Open WebUI Pipe implementation using built-in Open WebUI pipe/function behavior. Current version: `0.0.6-native-followup-routing`.

- `native_pipeline/dynamic_tool/owui_native_deep_research_pipe.py`  
  Native Open WebUI Pipe implementation with a dynamic tool loop, Open WebUI tool discovery, MCP/GIS integration, REST-agent fallback behavior, and native KB/GIS routing fixes. Current version: `0.4.7-kb-retrieval-fix`.

- `native_pipeline/multiagent/owui_native_deep_research_multiagent.py`  
  Native Open WebUI multi-agent research pipe with main-agent routing, specialist agents, KB-scoped querying, citations, and OpenWebUI model specialist support. Current version: `0.9.4-mainagentyulong-openwebui-router`.

- `native_pipeline/multiagent/openwebui_native_delegate_agent_tools.py`  
  OpenWebUI native delegate tools for a main-agent plus KB/GIS/Web specialist model setup. Current source: `openwebui_native_delegate_agent_tools_v5_1_stream_fix_final.py`.

## Requirements

The pipeline headers list their runtime dependencies. The common packages are:

```bash
pip install "httpx>=0.27.0" "pydantic>=2.0.0"
```

The external LangGraph pipeline also requires:

```bash
pip install "langgraph>=0.2.0"
```

## Version History

Each historical source snapshot was committed as a separate version step:

- External pipeline: `0.1.0` through `0.1.9`
- Native pipeline: `v001` through `v006`
- Dynamic tool pipeline: `v007`, `v008`, `v010` through `v015`, `v017` through `v022`, `v024` through `v031`, `v033` through `v042`, and `0.4.3` through `0.4.7`
- Multiagent pipeline: initial multi-agent snapshots, `0.6.0` through `0.9.0`, `0.9.2`, `0.9.3`, and `0.9.4`
- Delegate agent tools: `v5.1 stream fix final`

Use Git history to inspect a specific file's version history:

```bash
git log --oneline -- external_pipeline/owui_deep_research_langgraph_pipeline.py
git log --oneline -- native_pipeline/owui_native_deep_research_pipe.py
git log --oneline -- native_pipeline/dynamic_tool/owui_native_deep_research_pipe.py
git log --oneline -- native_pipeline/multiagent/owui_native_deep_research_multiagent.py
git log --oneline -- native_pipeline/multiagent/openwebui_native_delegate_agent_tools.py
```

To view or restore a historical version:

```bash
git show <commit>:external_pipeline/owui_deep_research_langgraph_pipeline.py
git checkout <commit> -- native_pipeline/dynamic_tool/owui_native_deep_research_pipe.py
```

## Local Configuration

Runtime secrets and deployment-specific values should stay outside the repository. In this workspace, `config.txt` is intentionally excluded locally because it contains service tokens and knowledge IDs.

Do not commit chat exports, local logs, service tokens, knowledge IDs, or one-off patch notes unless they are intentionally being turned into project documentation.
