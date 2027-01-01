"""Questions about results, answered by a language model that looks things up in ECHO."""
import asyncio
import json
from typing import AsyncIterator

from fastapi import APIRouter, HTTPException, Request
from starlette.responses import StreamingResponse

from app.api.schemas import AssistantQuestion, AssistantStatus
from app.assistant import conversation
from app.core.settings import settings
from app.core.visitors import spend

router = APIRouter()

_QUIET_SECONDS = 15   # proxies give up on connections where nothing happens


async def _as_lines(events: AsyncIterator[dict]) -> AsyncIterator[str]:
    """Server-sent events, with a comment now and then while there is nothing to say"""
    coming = asyncio.ensure_future(anext(events, None))
    try:
        while True:
            done, _ = await asyncio.wait({coming}, timeout=_QUIET_SECONDS)
            if not done:
                yield ": still here\n\n"
                continue
            event = coming.result()
            if event is None:
                return
            yield f"data: {json.dumps(event, ensure_ascii=False)}\n\n"
            coming = asyncio.ensure_future(anext(events, None))
    finally:
        if not coming.done():   # the person has left: the language model needn't go on
            coming.cancel()
            await asyncio.wait({coming})
        await events.aclose()


@router.get("/assistant", response_model=AssistantStatus)
async def assistant_status():
    return {"offered": bool(settings.ASSISTANT_URL), "ready": await conversation.is_ready(), "model": settings.ASSISTANT_NAME}


@router.post("/assistant/ask", response_class=StreamingResponse,
             responses={200: {"content": {"text/event-stream": {}}, "description": "Events, each a line of JSON after `data:`"}})
async def ask_assistant(http_request: Request, question: AssistantQuestion):
    """Answers the last message. What is looked up, the sources and the text arrive one by one."""
    if not settings.ASSISTANT_URL:
        raise HTTPException(status_code=404, detail="This server has no assistant")
    if question.messages[-1].role != "user" or not question.messages[-1].text.strip():
        raise HTTPException(status_code=400, detail="Ask a question")
    if conversation.is_busy():
        raise HTTPException(status_code=503, detail="Many people are asking right now. Try again in a minute.", headers={"Retry-After": "60"})
    spend(getattr(http_request.state, "visitor", None), "questions", 1, settings.VISITOR_QUESTIONS_PER_DAY,
          f"You can ask {settings.VISITOR_QUESTIONS_PER_DAY} questions per day. Try again tomorrow.")

    # Proxies such as nginx would otherwise hold it back until it is complete
    return StreamingResponse(_as_lines(conversation.events(http_request, question)), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})
