from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Request
from linebot.v3.messaging import (
    ApiClient,
    Configuration,
    MessagingApi,
    ReplyMessageRequest,
    TextMessage,
)
from linebot.v3.webhook import WebhookHandler
from linebot.v3.webhooks import MessageEvent, TextMessageContent
from sqlalchemy import event

from config import settings
from rag_engine import initialize_rag_pipeline

configuration = Configuration(access_token=settings.line_channel_access_token)
handler = WebhookHandler(settings.line_channel_secret)

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.rag_chain = initialize_rag_pipeline()
    yield

app = FastAPI(lifespan=lifespan)

@app.get("/health")
async def health():
    return {"status": "ok"}

@app.post("/callback")
async def callback(request: Request):
    signature = request.headers.get("X-Line-Signature")
    body = await request.body()
    try:
        handler.handle(body.decode("utf-8"), signature)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"status": "ok"}

@handler.add(MessageEvent, message=TextMessageContent)
def handle_message(event: MessageEvent):
    user_question = event.message.text
    session_id = event.source.user_id

    rag_chain = app.state.rag_chain
    try:
        answer = rag_chain.invoke(
            {"input": user_question},
            config={"configurable": {"session_id": session_id}},
        )
    except Exception as e:
        answer = f"Error processing your question: {str(e)}"

    if len(answer) > 5000:
        answer = answer[:4997] + "..."

    with ApiClient(configuration) as client:
        line_bot_api = MessagingApi(client)
        line_bot_api.reply_message(
            ReplyMessageRequest(
                reply_token=event.reply_token,
                messages=[TextMessage(text=answer)]
            )
        )