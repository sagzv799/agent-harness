class ModelProviderError(Exception):
    """Base exception for model provider failures."""


class ModelTimeoutError(ModelProviderError):
    """The provider did not respond within the timeout."""


class ModelConnectionError(ModelProviderError):
    """Unable to communicate with the provider."""


class ModelRateLimitError(ModelProviderError):
    """The provider rejected the request due to rate limits."""


class ModelRequestError(ModelProviderError):
    """The provider rejected the request."""


class ModelUnavailableError(ModelProviderError):
    """The provider is temporarily unavailable."""


class ModelResponseError(ModelProviderError):
    """The provider returned an invalid response."""
