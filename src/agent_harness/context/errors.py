class ContextError(RuntimeError):
    """Base context engineering error."""


class ContextWindowExceeded(ContextError):
    """Required context cannot fit within the budget."""


class InvalidConversation(ContextError):
    """Conversation contains invalid message relationships."""


class ArtifactError(ContextError):
    """Artifact storage or retrieval failed."""
