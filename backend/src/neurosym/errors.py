"""Shared error type for the neuro-symbolic and causal engines."""


class NeuroSymInputError(ValueError):
    """The caller gave a graph, network, numbers or evidence that cannot be used."""