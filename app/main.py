from fastapi import FastAPI

from app.api import router


def create_app() -> FastAPI:
    application = FastAPI()

    @application.get("/")
    async def root():
        return {"status": "ready"}

    application.include_router(router, prefix="/v1")
    return application


app = create_app()

