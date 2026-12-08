from languagemodelcommon.exceptions.bailey_exception import BaileyException


class ModelConfigurationException(BaileyException):
    """Raised when the model configuration cannot yield a usable model."""
