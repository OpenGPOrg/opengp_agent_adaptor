class OpenGPError(RuntimeError):
    """An OpenGP request failed."""


class ProtocolError(OpenGPError):
    """The response or conversation cannot safely be used for tool routing."""


class InferenceError(OpenGPError):
    """The distributed session failed or generation did not finish."""


class ContextError(InferenceError):
    """The supplied conversation exceeds the session's effective context."""
