"""ASGI entry point.

Start the server from the project folder with::

    uvicorn src.waterwise.api.main:app --reload

The application itself is imported from the installed ``waterwise`` package. This keeps the saved models readable,
no matter which of the two module paths is used to start the server.
"""

from __future__ import annotations

from waterwise.api.app import create_app
from waterwise.config import configure_logging

configure_logging()
app = create_app()
