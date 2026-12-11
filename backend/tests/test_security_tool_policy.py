from src.security.tool_policy import (
    DEFAULT_POLICY,
    RISK_READ,
    RISK_SENSITIVE,
    ToolPolicy,
)


def test_builtin_tools_are_read():
    for name in ("calculator", "current_time", "rag_search", "memory_search"):
        assert DEFAULT_POLICY.classify(name) == RISK_READ
        assert DEFAULT_POLICY.needs_approval(name) is False


def test_mcp_and_utcp_tools_are_read():
    assert DEFAULT_POLICY.classify("mcp_local_word_count") == RISK_READ
    assert DEFAULT_POLICY.classify("utcp_omnigen_slugify") == RISK_READ


def test_unknown_tool_is_sensitive_by_default():
    for name in ("write_file", "run_command", "send_email", "delete_memory"):
        assert DEFAULT_POLICY.classify(name) == RISK_SENSITIVE
        assert DEFAULT_POLICY.needs_approval(name) is True


def test_bare_prefix_and_lookalikes_are_sensitive():
    for name in ("mcp_", "utcp_", "mcp", "xmcp_local_tool", "Calculator", "calculator "):
        assert DEFAULT_POLICY.classify(name) == RISK_SENSITIVE, name


def test_non_string_or_empty_name_is_sensitive():
    for name in (None, "", 5, ["calculator"]):
        assert DEFAULT_POLICY.classify(name) == RISK_SENSITIVE


def test_explicit_sensitive_list_beats_the_read_prefix_and_read_list():
    policy = ToolPolicy(sensitive_tools=frozenset({"mcp_local_delete", "calculator"}))
    assert policy.classify("mcp_local_delete") == RISK_SENSITIVE
    assert policy.classify("calculator") == RISK_SENSITIVE
    assert policy.classify("mcp_local_word_count") == RISK_READ


def test_custom_read_list_replaces_the_default():
    policy = ToolPolicy(read_tools=frozenset({"only_this"}), read_prefixes=())
    assert policy.classify("only_this") == RISK_READ
    assert policy.classify("calculator") == RISK_SENSITIVE
    assert policy.classify("mcp_local_word_count") == RISK_SENSITIVE