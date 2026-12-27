from __future__ import annotations

import asyncio
import base64
import json
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, EmailStr, Field
from starlette.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocketDisconnect, WebSocketState
from sqlalchemy.exc import IntegrityError
from google.genai import types

from app import agent, commerce, voice
from app.mcp_server import AuthenticatedMcpApp, mcp

WEB_DIR = Path(__file__).resolve().parent.parent / "web"
commerce.initialize()
bearer_scheme = HTTPBearer(auto_error=False)


def authenticated_user(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
) -> dict[str, Any]:
    if credentials is None:
        raise HTTPException(status_code=401, detail="Bearer token required")
    user = commerce.user_for_token(credentials.credentials)
    if not user:
        raise HTTPException(status_code=401, detail="Invalid or expired bearer token")
    return user


@asynccontextmanager
async def lifespan(_: FastAPI):
    async with mcp.session_manager.run():
        simulator = asyncio.create_task(_simulate_orders())
        try:
            yield
        finally:
            simulator.cancel()
            try:
                await simulator
            except asyncio.CancelledError:
                pass


async def _simulate_orders() -> None:
    while True:
        await asyncio.to_thread(commerce.advance_order_statuses)
        await asyncio.sleep(5)


app = FastAPI(title="Twiggy Commerce and Genie", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://indiaaiopen.acciojob.com"],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["Mcp-Session-Id", "Mcp-Protocol-Version", "WWW-Authenticate"],
)


class EvalProfile(BaseModel):
    diet: str = "veg"
    allergens: list[str] = Field(default_factory=list)
    city: str
    budget: int = 500


class SignupRequest(EvalProfile):
    email: EmailStr
    password: str = Field(min_length=8)
    address: str = ""


class LoginRequest(BaseModel):
    email: EmailStr
    password: str


class ProfileUpdate(BaseModel):
    diet: str | None = None
    allergens: list[str] | None = None
    city: str | None = None
    budget: int | None = None
    address: str | None = None
    lat: float | None = None
    lng: float | None = None


class CartItemRequest(BaseModel):
    dish_id: str
    quantity: int = Field(default=1, ge=1, le=50)


class PlaceOrderRequest(BaseModel):
    confirmation_id: str
    confirm_over_2000: bool = False


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None


class VoiceSpeechRequest(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


MAX_VOICE_AUDIO_BYTES = 10 * 1024 * 1024
VOICE_AUDIO_TYPES = {
    "audio/aac",
    "audio/flac",
    "audio/m4a",
    "audio/mp3",
    "audio/mp4",
    "audio/mpeg",
    "audio/ogg",
    "audio/opus",
    "audio/wav",
    "audio/webm",
}


def _commerce_call(call: Any, *args: Any, **kwargs: Any) -> Any:
    try:
        return call(*args, **kwargs)
    except commerce.CommerceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.exception_handler(commerce.CommerceError)
async def handle_commerce_error(_: Any, exc: commerce.CommerceError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(WEB_DIR / "index.html")


@app.post("/api/eval/token")
def eval_token(profile: EvalProfile):
    try:
        _, token = commerce.create_user(profile.model_dump())
    except commerce.CommerceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"token": token}


@app.post("/api/auth/signup")
def signup(data: SignupRequest):
    try:
        user, token = commerce.create_user(
            data.model_dump(exclude={"email", "password"}),
            email=str(data.email),
            password=data.password,
        )
    except commerce.CommerceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except IntegrityError as exc:
        message = str(exc.orig)
        if "users.email" in message or "users_email_key" in message:
            raise HTTPException(status_code=409, detail="An account with this email already exists") from exc
        raise
    return {"token": token, "user": user}


@app.post("/api/auth/login")
def login(data: LoginRequest):
    try:
        return {"token": commerce.login(str(data.email), data.password)}
    except commerce.CommerceError as exc:
        raise HTTPException(status_code=401, detail=str(exc)) from exc


@app.get("/api/profile")
def get_profile(user: dict[str, Any] = Depends(authenticated_user)):
    return user


@app.patch("/api/profile")
def patch_profile(data: ProfileUpdate, user: dict[str, Any] = Depends(authenticated_user)):
    try:
        return commerce.update_profile(user["id"], data.model_dump(exclude_unset=True))
    except commerce.CommerceError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/restaurants")
def restaurants(
    query: str = "",
    cuisine: str = "",
    max_price: int | None = Query(default=None, ge=0),
    min_rating: float | None = Query(default=None, ge=0, le=5),
    max_eta_minutes: int | None = Query(default=None, ge=0),
    veg_only: bool = False,
    limit: int = Query(default=20, ge=1, le=120),
    user: dict[str, Any] = Depends(authenticated_user),
):
    return commerce.search_restaurants(
        user, query, cuisine, max_price, min_rating, max_eta_minutes, limit, veg_only
    )


@app.get("/api/restaurants/{restaurant_id}/menu")
def menu(restaurant_id: str, user: dict[str, Any] = Depends(authenticated_user)):
    return _commerce_call(commerce.get_menu, user, restaurant_id)


@app.get("/api/cart")
def cart(user: dict[str, Any] = Depends(authenticated_user)):
    return commerce.view_cart(user)


@app.post("/api/cart/items")
def add_cart_item(data: CartItemRequest, user: dict[str, Any] = Depends(authenticated_user)):
    return _commerce_call(commerce.add_to_cart, user, data.dish_id, data.quantity)


@app.delete("/api/cart/items/{dish_id}")
def remove_cart_item(dish_id: str, user: dict[str, Any] = Depends(authenticated_user)):
    return _commerce_call(commerce.set_cart_quantity, user, dish_id, 0)


@app.post("/api/orders/preview")
def order_preview(user: dict[str, Any] = Depends(authenticated_user)):
    return _commerce_call(commerce.preview_order, user)


@app.post("/api/orders")
def order(data: PlaceOrderRequest, user: dict[str, Any] = Depends(authenticated_user)):
    return _commerce_call(
        commerce.place_order, user, data.confirmation_id, data.confirm_over_2000
    )


@app.get("/api/orders")
def orders(user: dict[str, Any] = Depends(authenticated_user)):
    return commerce.list_orders(user)


@app.get("/api/orders/{order_id}")
def track_order(order_id: str, user: dict[str, Any] = Depends(authenticated_user)):
    return _commerce_call(commerce.track_order, user, order_id)


ORDER_STREAM_POLL_SECONDS = 1


@app.get("/api/orders/{order_id}/stream")
async def stream_order_status(
    order_id: str,
    request: Request,
    user: dict[str, Any] = Depends(authenticated_user),
):
    order = _commerce_call(commerce.track_order, user, order_id)

    async def events():
        current = order
        previous_status = current["status"]
        yield (
            "event: order_status\n"
            f"data: {json.dumps({'order_id': order_id, 'status': current['status']})}\n\n"
        )
        while current["status"] not in ("DELIVERED", "CANCELLED"):
            await asyncio.sleep(ORDER_STREAM_POLL_SECONDS)
            if await request.is_disconnected():
                return
            current = await asyncio.to_thread(
                commerce.track_order, user, order_id
            )
            if current["status"] != previous_status:
                previous_status = current["status"]
                yield (
                    "event: order_status\n"
                    f"data: {json.dumps({'order_id': order_id, 'status': current['status']})}\n\n"
                )

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/api/orders/{order_id}/cancel")
def cancel_order(order_id: str, user: dict[str, Any] = Depends(authenticated_user)):
    return _commerce_call(commerce.cancel_order, user, order_id)


@app.post("/api/chat")
async def chat(data: ChatRequest, user: dict[str, Any] = Depends(authenticated_user)):
    try:
        return await agent.handle_chat(user, data.session_id, data.message)
    except commerce.CommerceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/chat/stream")
async def chat_stream(data: ChatRequest, user: dict[str, Any] = Depends(authenticated_user)):
    try:
        result = await agent.handle_chat(user, data.session_id, data.message)
    except commerce.CommerceError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    async def events():
        for event in result.get("events", []):
            if event.get("type") != "tool":
                continue
            trace = _tool_trace_summary(event)
            yield f"event: tool\ndata: {json.dumps(trace, ensure_ascii=False)}\n\n"
        response = {key: value for key, value in result.items() if key != "events"}
        yield f"event: final\ndata: {json.dumps(response, ensure_ascii=False)}\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")


@app.post("/api/voice/transcribe")
async def voice_transcribe(
    request: Request,
    user: dict[str, Any] = Depends(authenticated_user),
):
    mime_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if mime_type not in VOICE_AUDIO_TYPES:
        raise HTTPException(status_code=415, detail="Unsupported audio format")

    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > MAX_VOICE_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio recording exceeds 10 MB")

    chunks = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > MAX_VOICE_AUDIO_BYTES:
            raise HTTPException(status_code=413, detail="Audio recording exceeds 10 MB")
        chunks.append(chunk)
    audio = b"".join(chunks)
    if not audio:
        raise HTTPException(status_code=400, detail="Audio recording is empty")

    try:
        transcript = await asyncio.to_thread(voice.transcribe_audio, audio, mime_type)
    except voice.VoiceConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except voice.VoiceProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return {"transcript": transcript}


@app.post("/api/voice/speak")
async def voice_speak(
    data: VoiceSpeechRequest,
    user: dict[str, Any] = Depends(authenticated_user),
):
    try:
        audio = await asyncio.to_thread(voice.synthesize_speech, data.text)
    except voice.VoiceConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except voice.VoiceProviderError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    return Response(
        content=audio,
        media_type="audio/wav",
        headers={"Cache-Control": "no-store"},
    )


@app.websocket("/api/voice/live")
async def voice_live(websocket: WebSocket):
    protocols = websocket.scope.get("subprotocols", [])
    bearer = next(
        (protocol.removeprefix("bearer.") for protocol in protocols if protocol.startswith("bearer.")),
        None,
    )
    if "twiggy.voice" not in protocols or not bearer:
        await websocket.close(code=4401, reason="Bearer token required")
        return
    user = commerce.user_for_token(bearer)
    if not user:
        await websocket.close(code=4401, reason="Invalid or expired bearer token")
        return

    await websocket.accept(subprotocol="twiggy.voice")
    tasks: list[asyncio.Task[None]] = []
    try:
        async with voice.live_transcription() as session, voice.live_speech() as speaker:
            start = await websocket.receive_json()
            if not isinstance(start, dict) or start.get("type") != "start":
                await websocket.close(code=4400, reason="Voice session start required")
                return
            session_id = start.get("session_id")
            if session_id is None:
                session_id = secrets.token_urlsafe(18)
            if not isinstance(session_id, str) or not session_id or len(session_id) > 128:
                await websocket.close(code=4400, reason="Invalid chat session id")
                return

            await websocket.send_json({"type": "ready", "session_id": session_id})
            transcripts: asyncio.Queue[str] = asyncio.Queue()
            processing_turn = False

            async def forward_audio():
                nonlocal processing_turn
                while True:
                    message = await websocket.receive()
                    if message["type"] == "websocket.disconnect":
                        return
                    audio = message.get("bytes")
                    if audio is not None:
                        if not audio or len(audio) > 16 * 1024 or len(audio) % 2:
                            await websocket.send_json(
                                {"type": "error", "detail": "Invalid live audio chunk"}
                            )
                            continue
                        if not processing_turn:
                            await session.send_realtime_input(
                                audio=types.Blob(
                                    data=audio,
                                    mime_type="audio/pcm;rate=16000",
                                )
                            )
                        continue
                    control = message.get("text")
                    if control:
                        try:
                            event = json.loads(control)
                        except json.JSONDecodeError:
                            await websocket.send_json(
                                {"type": "error", "detail": "Invalid voice control message"}
                            )
                            continue
                        if isinstance(event, dict) and event.get("type") == "stop":
                            return

            async def receive_transcripts():
                async for response in session.receive():
                    content = response.server_content
                    if not content:
                        continue
                    interim = content.interim_input_transcription
                    if interim and interim.text:
                        await websocket.send_json(
                            {"type": "interim", "text": interim.text}
                        )
                    final = content.input_transcription
                    if final and final.text and final.text.strip():
                        await transcripts.put(final.text.strip())

            async def process_turns():
                nonlocal processing_turn
                while True:
                    transcript = await transcripts.get()
                    await asyncio.sleep(0.35)
                    while True:
                        try:
                            transcript += " " + transcripts.get_nowait()
                        except asyncio.QueueEmpty:
                            break

                    processing_turn = True
                    transcript = transcript.strip()
                    await websocket.send_json(
                        {"type": "processing", "text": transcript}
                    )
                    try:
                        result = await agent.handle_chat(user, session_id, transcript)
                    except commerce.CommerceError as exc:
                        result = {
                            "session_id": session_id,
                            "reply": str(exc),
                            "events": [],
                        }

                    for event in result.get("events", []):
                        if event.get("type") == "tool":
                            await websocket.send_json(
                                {"type": "tool", "data": _tool_trace_summary(event)}
                            )
                    response = {
                        key: value for key, value in result.items() if key != "events"
                    }
                    await websocket.send_json({"type": "final", "data": response})
                    reply = response.get("reply", "")
                    if reply:
                        await websocket.send_json({"type": "speech_start"})
                        try:
                            async for audio_chunk in voice.stream_live_speech(
                                speaker, reply
                            ):
                                await websocket.send_json(
                                    {
                                        "type": "speech_chunk",
                                        "data": base64.b64encode(audio_chunk).decode(
                                            "ascii"
                                        ),
                                    }
                                )
                        except (voice.VoiceConfigurationError, voice.VoiceProviderError) as exc:
                            await websocket.send_json(
                                {"type": "speech_error", "detail": str(exc)}
                            )
                        else:
                            await websocket.send_json({"type": "speech_done"})
                    processing_turn = False

            tasks = [
                asyncio.create_task(forward_audio()),
                asyncio.create_task(receive_transcripts()),
                asyncio.create_task(process_turns()),
            ]
            done, pending = await asyncio.wait(
                tasks, return_when=asyncio.FIRST_COMPLETED
            )
            for task in pending:
                task.cancel()
            await asyncio.gather(*pending, return_exceptions=True)
            for task in done:
                if task.cancelled():
                    continue
                error = task.exception()
                if error:
                    raise error
    except WebSocketDisconnect:
        pass
    except (voice.VoiceConfigurationError, voice.VoiceProviderError) as exc:
        if websocket.application_state == WebSocketState.CONNECTED:
            await websocket.send_json({"type": "error", "detail": str(exc)})
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if websocket.application_state == WebSocketState.CONNECTED:
            await websocket.close()


def _tool_trace_summary(event: dict[str, Any]) -> dict[str, str]:
    tool = str(event.get("tool", "tool"))
    result = event.get("result")
    if isinstance(result, dict) and result.get("error"):
        summary = "Could not complete this action."
    elif tool == "search_restaurants":
        count = len(result) if isinstance(result, list) else 0
        summary = f"Found {count} matching restaurant{'s' if count != 1 else ''}."
    elif tool == "get_menu" and isinstance(result, dict):
        restaurant = result.get("restaurant", {}).get("name", "restaurant")
        count = len(result.get("dishes", []))
        summary = f"Checked {restaurant}'s menu; {count} compatible dish{'es' if count != 1 else ''}."
    elif tool == "preview_order" and isinstance(result, dict):
        count = len(result.get("items", []))
        summary = f"Prepared cart preview: ₹{result.get('total', 0)} for {count} item{'s' if count != 1 else ''}."
        if result.get("requires_extra_confirmation"):
            summary += " A second confirmation will be required."
    elif tool == "get_order_history" and isinstance(result, dict):
        count = result.get("orders_found", 0)
        summary = f"Checked your order history; found {count} past order{'s' if count != 1 else ''}."
    elif tool == "place_order" and isinstance(result, dict):
        summary = f"Order placed ({result.get('status', 'PLACED')})."
    elif tool in {"add_to_cart", "set_cart_quantity", "view_cart"} and isinstance(result, dict):
        count = len(result.get("items", []))
        if tool == "add_to_cart":
            action = "Added item"
        elif tool == "set_cart_quantity":
            arguments = event.get("arguments", {})
            action = "Removed item" if arguments.get("quantity") == 0 else "Updated cart"
        else:
            action = "Viewed cart"
        summary = f"{action}: {count} cart item{'s' if count != 1 else ''}, ₹{result.get('total', 0)}."
    elif tool in {"track_order", "cancel_order"} and isinstance(result, dict):
        action = "Tracked order" if tool == "track_order" else "Updated order"
        summary = f"{action}: {result.get('status', 'status unavailable')}."
    else:
        summary = f"Completed {tool.replace('_', ' ')}."
    return {"tool": tool, "summary": summary}


# FastMCP's HTTP app defines its own /mcp route, so mount it as the fallback root.
app.mount("/", AuthenticatedMcpApp(mcp.streamable_http_app()))
