"""FastAPI routes generated from the shared v1 operation registry."""

from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Query, Security
from fastapi.security import HTTPBearer
from sqlalchemy import Engine

from mi.api.security import BearerAuth, load_token
from mi.api.service import OPERATIONS, Service
from mi.core.settings import Settings, get_settings
from mi.db.engine import make_engine


def create_app(
    *,
    settings: Settings | None = None,
    engine: Engine | None = None,
    service: Service | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    token = load_token(settings)
    owned = engine is None and service is None
    service = service or Service(
        engine if engine is not None else make_engine(settings.require_pg_dsn()), settings
    )

    @asynccontextmanager
    async def lifespan(app):
        # Recheck at actual server startup as well as app construction.
        load_token(settings)
        try:
            yield
        finally:
            if owned:
                service.engine.dispose()

    app = FastAPI(
        title="Market Intelligence",
        version="1",
        lifespan=lifespan,
        dependencies=[Security(HTTPBearer(auto_error=False))],
    )
    app.add_middleware(BearerAuth, token=token)

    def endpoint(operation):
        def call(request):
            return service.execute(operation, request)

        call.__name__ = operation.name
        call.__annotations__ = {
            "request": Annotated[operation.request, Query()]
            if operation.method == "GET"
            else operation.request,
            "return": operation.response,
        }
        return call

    for operation in OPERATIONS:
        app.add_api_route(
            operation.path or f"/v1/{operation.name}",
            endpoint(operation),
            methods=[operation.method],
            response_model=operation.response,
            operation_id=operation.name,
        )
    return app
