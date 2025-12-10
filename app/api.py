from fastapi import APIRouter, status

from app.schemas import OptimizationRequest, OptimizationResponse
from app.service import service

router = APIRouter()


@router.get("/", status_code=status.HTTP_200_OK)
async def root():
    return {"status": "ready"}


@router.post("/optimize", response_model=OptimizationResponse)
async def optimize(request: OptimizationRequest) -> OptimizationResponse:
    return service.optimize(request)

