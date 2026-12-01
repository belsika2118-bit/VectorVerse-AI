from fastapi import HTTPException

from app.vectorstores.base import (
    ExperimentBusyError,
    IndexExistsError,
    IndexNotFoundError,
    IndexNotReadyError,
    InvalidRequestError,
    LibraryMissingError,
    ProviderNotConfiguredError,
    ProviderNotFoundError,
    ProviderNotIntegratedError,
    RemoteServiceError,
    VectorStoreError,
)

_STATUS_CODES: list[tuple[type[VectorStoreError], int]] = [
    (ProviderNotFoundError, 404),
    (IndexNotFoundError, 404),
    (IndexExistsError, 409),
    (IndexNotReadyError, 409),
    (ExperimentBusyError, 409),
    (ProviderNotIntegratedError, 501),
    (ProviderNotConfiguredError, 503),
    (LibraryMissingError, 503),
    (RemoteServiceError, 502),
    (InvalidRequestError, 400),
]


def http_error(exc: VectorStoreError) -> HTTPException:
    """Turn a vector store problem into a safe HTTP error."""
    for error_type, status_code in _STATUS_CODES:
        if isinstance(exc, error_type):
            return HTTPException(status_code=status_code, detail=str(exc))
    return HTTPException(status_code=500, detail="Vector store error.")