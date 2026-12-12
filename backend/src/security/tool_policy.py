"""Tool risk classes (Phase 26C-A). Pure Python, no project imports.

  read      - runs without asking: it only reads or computes (calculator, clock, search in
              the user's OWN documents and notes, and the MCP / UTCP tools listed by name).
  sensitive - may change something or reach outside (files, commands, network, writes).
              Needs the user's approval before it runs.

Default deny: a tool that is not on the read list is sensitive. A developer who adds
"write_file" tomorrow gets the approval step without having to remember it.

MCP and UTCP tools are listed one by one. Allowing a new remote tool in its client is not
enough to let it run unasked: its full agent name must also be added here.
"""

from dataclasses import dataclass

RISK_READ = "read"
RISK_SENSITIVE = "sensitive"

BUILTIN_READ_TOOLS = frozenset({"calculator", "current_time", "rag_search", "memory_search"})
# The text-only tools allowed today in src/mcp_tools/client.py and src/utcp_tools/client.py
REMOTE_READ_TOOLS = frozenset(
    {
        "mcp_local_word_count",
        "mcp_local_text_stats",
        "mcp_local_title_case",
        "utcp_omnigen_slugify",
        "utcp_omnigen_reading_time",
    }
)
READ_PREFIXES: tuple[str, ...] = ()  # no name is trusted just because of how it starts


# Phase 29: plugin tools. A plugin tool runs unasked only if the plugin registry listed it
# (compute permission only); every other "plugin_" name needs approval in EVERY mode.
PLUGIN_PREFIX = "plugin_"
_trusted_plugin_tools: frozenset[str] = frozenset()


def set_trusted_plugin_tools(names) -> None:
    global _trusted_plugin_tools
    _trusted_plugin_tools = frozenset(names)


def is_plugin_tool(name) -> bool:
    return isinstance(name, str) and name.startswith(PLUGIN_PREFIX)


def is_trusted_plugin_tool(name) -> bool:
    return name in _trusted_plugin_tools


@dataclass(frozen=True)
class ToolPolicy:
    read_tools: frozenset[str] = BUILTIN_READ_TOOLS | REMOTE_READ_TOOLS
    read_prefixes: tuple[str, ...] = READ_PREFIXES
    # Explicit list that always wins, even over a read prefix (for example "mcp_local_delete")
    sensitive_tools: frozenset[str] = frozenset()

    def classify(self, name) -> str:
        if not isinstance(name, str) or not name:
            return RISK_SENSITIVE
        if name in self.sensitive_tools:
            return RISK_SENSITIVE
        if name in self.read_tools:
            return RISK_READ
        for prefix in self.read_prefixes:
            if name.startswith(prefix) and len(name) > len(prefix):
                return RISK_READ
        return RISK_SENSITIVE

    def needs_approval(self, name) -> bool:
        return self.classify(name) == RISK_SENSITIVE


DEFAULT_POLICY = ToolPolicy()