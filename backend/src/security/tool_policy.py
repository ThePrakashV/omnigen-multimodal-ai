"""Tool risk classes (Phase 26C-A). Pure Python, no project imports.

  read      - runs without asking: it only reads or computes (calculator, clock, search in
              the user's OWN documents and notes, allowlisted MCP / UTCP tools).
  sensitive - may change something or reach outside (files, commands, network, writes).
              Needs the user's approval before it runs.

Default deny: a tool that is not on the read list is sensitive. A developer who adds
"write_file" tomorrow gets the approval step without having to remember it.

The agent engine only knows tools that were registered by our own code, and the "mcp_" /
"utcp_" tools only come from the allowlisted MCP / UTCP clients. A model cannot create a
tool name, it can only pick one from that list. So the prefix rule is safe.
"""

from dataclasses import dataclass

RISK_READ = "read"
RISK_SENSITIVE = "sensitive"

BUILTIN_READ_TOOLS = frozenset({"calculator", "current_time", "rag_search", "memory_search"})
READ_PREFIXES = ("mcp_", "utcp_")


@dataclass(frozen=True)
class ToolPolicy:
    read_tools: frozenset[str] = BUILTIN_READ_TOOLS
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