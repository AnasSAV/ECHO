from fastapi import APIRouter, Request

router = APIRouter()

@router.get("/session")
async def session_info(req: Request): return {"sid": req.state.sid}
