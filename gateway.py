import os
import json
import uuid
import logging
from contextlib import asynccontextmanager

import httpx
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse

# ============================================================
# CONFIGURATION
# ============================================================

load_dotenv()

NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY")
GATEWAY_API_KEY = os.getenv("GATEWAY_API_KEY")

NVIDIA_URL = "https://integrate.api.nvidia.com/v1/chat/completions"

# Public gateway model IDs -> NVIDIA upstream model IDs.
# Unknown incoming Claude model names preserve the previous Nemotron behavior.
DEFAULT_MODEL_ALIAS = "claude-nemotron"
MODEL_ALIASES = {
    "claude-nemotron": "nvidia/nemotron-3-ultra-550b-a55b",
    "nemotron": "nvidia/nemotron-3-ultra-550b-a55b",
    "nvidia/nemotron-3-ultra-550b-a55b": "nvidia/nemotron-3-ultra-550b-a55b",
    "claude-minimax": "minimaxai/minimax-m3.1-flash",
    "claude-opus-5-5": "minimaxai/minimax-m3.1-flash",
    "claude-haiku-4-5": "moonshotai/kimi-k3.1-pro",
    "kimi-k3.1-pro": "moonshotai/kimi-k3.1-pro",
    "moonshotai/kimi-k3.1-pro": "moonshotai/kimi-k3.1-pro",
    "anthropic/claude-minimax-m3-1-flash": "minimaxai/minimax-m3.1-flash",
    "claude-sonnet-4-5-minimax": "minimaxai/minimax-m3.1-flash",
    "minimax": "minimaxai/minimax-m3.1-flash",
    "minimax-m3.1-flash": "minimaxai/minimax-m3.1-flash",
    "minimaxai/minimax-m3.1-flash": "minimaxai/minimax-m3.1-flash",
}

def resolve_model(requested_model):
    client_model = requested_model or DEFAULT_MODEL_ALIAS
    upstream_model = MODEL_ALIASES.get(
        str(client_model).strip().lower(),
        MODEL_ALIASES[DEFAULT_MODEL_ALIAS]
    )
    return upstream_model, str(client_model)

TIMEOUT = httpx.Timeout(
    connect=10.0,
    read=300.0,
    write=30.0,
    pool=10.0
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)

logger = logging.getLogger("nemotron-gateway")


# ============================================================
# APPLICATION LIFECYCLE
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("------------------------------------")
    logger.info("PEXXORAA Nemotron Gateway Started")
    logger.info("Available models: %s", ", ".join(sorted(MODEL_ALIASES)))
    logger.info("Streaming: Enabled")
    logger.info("Tool translation: Enabled")
    logger.info("------------------------------------")

    yield

    logger.info("PEXXORAA Nemotron Gateway stopped")


app = FastAPI(
    title="PEXXORAA Nemotron Gateway",
    version="3.0.0",
    lifespan=lifespan
)


# ============================================================
# REQUEST BODY SIZE PROTECTION
# ============================================================

MAX_REQUEST_SIZE = 10 * 1024 * 1024  # 10 MiB


class RequestSizeLimitMiddleware:

    def __init__(self, app, max_size=MAX_REQUEST_SIZE):
        self.app = app
        self.max_size = max_size

    async def __call__(self, scope, receive, send):

        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        content_length = None

        for name, value in scope.get("headers", []):
            if name.lower() == b"content-length":
                try:
                    content_length = int(value)
                except ValueError:
                    await self._reject(send, 400, "Invalid Content-Length")
                    return
                break

        if content_length is not None and content_length > self.max_size:
            await self._reject(send, 413, "Request body too large")
            return

        received = 0
        rejected = False

        async def limited_receive():
            nonlocal received, rejected

            message = await receive()

            if message["type"] == "http.request":
                received += len(message.get("body", b""))

                if received > self.max_size:
                    rejected = True
                    raise RequestBodyTooLarge()

            return message

        async def limited_send(message):
            if rejected and message["type"] == "http.response.start":
                return
            if rejected and message["type"] == "http.response.body":
                return
            await send(message)

        try:
            await self.app(scope, limited_receive, limited_send)
        except RequestBodyTooLarge:
            await self._reject(send, 413, "Request body too large")

    async def _reject(self, send, status, detail):
        body = json.dumps({"detail": detail}).encode()

        await send({
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
        })

        await send({
            "type": "http.response.body",
            "body": body,
        })


class RequestBodyTooLarge(Exception):
    pass


app.add_middleware(
    RequestSizeLimitMiddleware,
    max_size=MAX_REQUEST_SIZE
)


# ============================================================
# AUTHENTICATION
# ============================================================

def authenticate(
    authorization: str = "",
    x_api_key: str = ""
):
    if not GATEWAY_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="Gateway API key is not configured"
        )

    bearer_token = ""

    if authorization.startswith("Bearer "):
        bearer_token = authorization[7:].strip()

    supplied_key = bearer_token or x_api_key

    if supplied_key != GATEWAY_API_KEY:
        raise HTTPException(
            status_code=401,
            detail="Invalid gateway API key"
        )


# ============================================================
# CONTENT CONVERSION
# ============================================================

def convert_image_block(block):
    """Convert an Anthropic image block to NVIDIA OpenAI-compatible format."""
    source = block.get("source") or {}
    source_type = source.get("type")

    if source_type == "url":
        image_url = source.get("url")
    elif source_type == "base64":
        media_type = source.get("media_type", "image/jpeg")
        image_data = source.get("data")
        if not image_data:
            raise HTTPException(status_code=400, detail="Image data is missing")
        image_url = f"data:{media_type};base64,{image_data}"
    else:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image source; expected url or base64"
        )

    if not image_url:
        raise HTTPException(status_code=400, detail="Image URL is missing")

    return {"type": "image_url", "image_url": {"url": image_url}}


def convert_content(content):
    """Convert Anthropic text/image content into NVIDIA message content."""
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        parts = []
        has_image = False

        for item in content:
            if not isinstance(item, dict):
                continue

            block_type = item.get("type")
            if block_type == "text":
                parts.append({"type": "text", "text": item.get("text", "")})
            elif block_type == "image":
                parts.append(convert_image_block(item))
                has_image = True

        if has_image:
            return parts

        return "\n".join(
            part.get("text", "")
            for part in parts
            if part.get("type") == "text"
        )

    return ""


# ============================================================
# ANTHROPIC TOOLS -> NVIDIA TOOLS
# ============================================================

def convert_tools(anthropic_tools):

    tools = []

    for tool in anthropic_tools:

        if not isinstance(tool, dict):
            continue

        name = tool.get("name")

        if not name:
            continue

        tools.append({
            "type": "function",
            "function": {
                "name": name,
                "description": tool.get("description", ""),
                "parameters": tool.get(
                    "input_schema",
                    {
                        "type": "object",
                        "properties": {}
                    }
                )
            }
        })

    return tools


# ============================================================
# ANTHROPIC MESSAGES -> NVIDIA MESSAGES
# ============================================================

def convert_messages(body):

    messages = []

    system = body.get("system")

    if system:

        messages.append({
            "role": "system",
            "content": convert_content(system)
        })

    for message in body.get("messages", []):

        role = message.get("role")

        # Claude Desktop may send system instructions as a message
        # instead of using the top-level Anthropic `system` field.
        # NVIDIA's OpenAI-compatible endpoint accepts system messages.
        if role == "developer":
            role = "system"

        if role not in ("system", "user", "assistant"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported message role: {role}"
            )

        content = message.get("content", "")

        if isinstance(content, str):

            messages.append({
                "role": role,
                "content": content
            })

            continue

        if not isinstance(content, list):

            raise HTTPException(
                status_code=400,
                detail="Unsupported message content format"
            )

        text_parts = []
        multimodal_parts = []
        has_image = False
        tool_calls = []
        tool_results = []

        for block in content:

            if not isinstance(block, dict):
                continue

            block_type = block.get("type")

            # -------------------------------
            # TEXT
            # -------------------------------

            if block_type == "text":

                text_value = block.get("text", "")
                text_parts.append(text_value)
                multimodal_parts.append({
                    "type": "text",
                    "text": text_value
                })

            # -------------------------------
            # TOOL USE
            # -------------------------------

            elif block_type == "tool_use":

                tool_calls.append({
                    "id": block["id"],
                    "type": "function",
                    "function": {
                        "name": block["name"],
                        "arguments": json.dumps(
                            block.get("input", {})
                        )
                    }
                })

            # -------------------------------
            # TOOL RESULT
            # -------------------------------

            elif block_type == "tool_result":

                result_content = convert_content(
                    block.get("content", "")
                )

                tool_results.append({
                    "role": "tool",
                    "tool_call_id": block["tool_use_id"],
                    "content": result_content
                })

            # -------------------------------
            # IMAGE
            # -------------------------------

            elif block_type == "image":

                multimodal_parts.append(convert_image_block(block))
                has_image = True

            # Other metadata blocks, such as cache_control,
            # are ignored by this gateway.

        # Preserve assistant tool-call structure.

        if role == "assistant" and tool_calls:

            assistant_message = {
                "role": "assistant",
                "tool_calls": tool_calls
            }

            if text_parts:
                assistant_message["content"] = "\n".join(
                    text_parts
                )

            messages.append(assistant_message)

        else:

            # Tool results must follow the assistant's
            # tool-call message in the OpenAI conversation.

            messages.extend(tool_results)

            if text_parts or has_image:

                message_content = (
                    multimodal_parts
                    if has_image
                    else "\n".join(text_parts)
                )

                messages.append({
                    "role": role,
                    "content": message_content
                })

    return messages


# ============================================================
# BUILD NVIDIA REQUEST
# ============================================================

def make_nvidia_payload(body, stream=False, upstream_model=None):

    payload = {
        "model": upstream_model or MODEL_ALIASES[DEFAULT_MODEL_ALIAS],
        "messages": convert_messages(body),
        "max_tokens": body.get("max_tokens", 1024),
        "stream": stream
    }

    # Sampling parameters

    for key in ("temperature", "top_p"):

        if key in body:
            payload[key] = body[key]

    # Stop sequences

    if "stop_sequences" in body:

        payload["stop"] = body["stop_sequences"]

    # Tools

    anthropic_tools = body.get("tools", [])

    if anthropic_tools:

        payload["tools"] = convert_tools(
            anthropic_tools
        )

        choice = body.get(
            "tool_choice",
            {"type": "auto"}
        )

        if not isinstance(choice, dict):
            raise HTTPException(
                status_code=400,
                detail="tool_choice must be an object"
            )

        choice_type = choice.get("type", "auto")

        if choice_type not in ("auto", "any", "tool"):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid tool_choice type: {choice_type}"
            )

        if choice_type == "tool":
            tool_name = choice.get("name")
            if not isinstance(tool_name, str) or not tool_name.strip():
                raise HTTPException(
                    status_code=400,
                    detail="Named tool choice requires a valid name"
                )

        elif choice.get("name") is not None:
            raise HTTPException(
                status_code=400,
                detail=f"tool_choice type '{choice_type}' cannot have a name"
            )

        if choice_type == "auto":

            payload["tool_choice"] = "auto"

        elif choice_type == "any":

            payload["tool_choice"] = "required"

        elif choice_type == "tool":

            tool_name = choice.get("name")

            if not tool_name:
                raise HTTPException(
                    status_code=400,
                    detail="Named tool choice requires a name"
                )

            payload["tool_choice"] = {
                "type": "function",
                "function": {
                    "name": tool_name
                }
            }

        if choice.get("disable_parallel_tool_use"):

            payload["parallel_tool_calls"] = False

    return payload


# ============================================================
# NVIDIA RESPONSE -> ANTHROPIC RESPONSE
# ============================================================

def convert_response(data, client_model):

    if not data.get("choices"):

        raise HTTPException(
            status_code=502,
            detail="NVIDIA returned no completion choices"
        )

    choice = data["choices"][0]

    message = choice.get("message", {})

    content = []

    # Text response

    text = message.get("content")

    if isinstance(text, str) and text:

        content.append({
            "type": "text",
            "text": text
        })

    # Tool calls

    for call in message.get("tool_calls") or []:

        function = call.get("function", {})

        try:

            arguments = json.loads(
                function.get("arguments", "{}")
            )

        except json.JSONDecodeError:

            raise HTTPException(
                status_code=502,
                detail="NVIDIA returned invalid tool arguments"
            )

        content.append({
            "type": "tool_use",
            "id": call.get("id", "call_" + uuid.uuid4().hex),
            "name": function.get("name", "unknown_tool"),
            "input": arguments
        })

    # Stop reason

    finish_reason = choice.get("finish_reason")

    if finish_reason == "tool_calls":

        stop_reason = "tool_use"

    elif finish_reason == "length":

        stop_reason = "max_tokens"

    else:

        stop_reason = "end_turn"

    # Usage

    usage = data.get("usage") or {}

    return {
        "id": "msg_" + uuid.uuid4().hex,
        "type": "message",
        "role": "assistant",
        "model": client_model,
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": usage.get(
                "prompt_tokens", 0
            ),
            "output_tokens": usage.get(
                "completion_tokens", 0
            )
        }
    }


# ============================================================
# SSE EVENT HELPER
# ============================================================

def sse_event(name, data):

    return (
        f"event: {name}\n"
        f"data: {json.dumps(data)}\n\n"
    )


# ============================================================
# TRUE NVIDIA STREAMING
# ============================================================

@asynccontextmanager
async def nvidia_stream_with_retry(
    client,
    headers,
    payload,
    max_attempts=4
):
    import asyncio

    retryable_statuses = {429, 500, 502, 503, 504}

    for attempt in range(max_attempts):

        try:
            request = client.build_request(
                "POST",
                NVIDIA_URL,
                headers=headers,
                json=payload
            )

            response = await client.send(
                request,
                stream=True
            )

        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout) as exc:

            if attempt == max_attempts - 1:
                raise

            delay = min(2 ** attempt, 8)

            logger.warning(
                "NVIDIA streaming connection failed: %s. "
                "Retry %s/%s in %s seconds",
                str(exc),
                attempt + 1,
                max_attempts - 1,
                delay
            )

            await asyncio.sleep(delay)
            continue

        if response.status_code in retryable_statuses:

            if attempt < max_attempts - 1:

                error_body = await response.aread()

                await response.aclose()

                delay = min(2 ** attempt, 8)

                logger.warning(
                    "NVIDIA streaming returned HTTP %s: %s. "
                    "Retry %s/%s in %s seconds",
                    response.status_code,
                    error_body.decode("utf-8", errors="replace"),
                    attempt + 1,
                    max_attempts - 1,
                    delay
                )

                await asyncio.sleep(delay)
                continue

        try:
            yield response
        finally:
            await response.aclose()

        return


async def stream_nvidia_response(payload, client_model):

    message_id = "msg_" + uuid.uuid4().hex

    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Content-Type": "application/json"
    }

    block_index = 0
    text_block_index = None

    tool_blocks = {}

    stop_reason = "end_turn"

    output_tokens = 0

    try:

        async with httpx.AsyncClient(
            timeout=TIMEOUT
        ) as client:

            async with nvidia_stream_with_retry(
                client,
                headers,
                payload
            ) as response:

                # NVIDIA API error

                if response.is_error:

                    error_text = await response.aread()

                    error_message = error_text.decode(
                        "utf-8",
                        errors="replace"
                    )

                    logger.error(
                        "NVIDIA streaming API error %s: %s",
                        response.status_code,
                        error_message
                    )

                    yield sse_event(
                        "error",
                        {
                            "type": "error",
                            "error": {
                                "type": "api_error",
                                "message": error_message
                            }
                        }
                    )

                    return

                # Message start

                yield sse_event(
                    "message_start",
                    {
                        "type": "message_start",
                        "message": {
                            "id": message_id,
                            "type": "message",
                            "role": "assistant",
                            "model": client_model,
                            "content": [],
                            "stop_reason": None,
                            "stop_sequence": None,
                            "usage": {
                                "input_tokens": 0,
                                "output_tokens": 0
                            }
                        }
                    }
                )

                # Read NVIDIA SSE stream

                async for line in response.aiter_lines():

                    if not line.startswith("data:"):
                        continue

                    raw = line[5:].strip()

                    if raw == "[DONE]":
                        break

                    try:

                        chunk = json.loads(raw)

                    except json.JSONDecodeError:

                        continue

                    # Usage

                    usage = chunk.get("usage") or {}

                    output_tokens = usage.get(
                        "completion_tokens",
                        output_tokens
                    )

                    choices = chunk.get("choices", [])

                    if not choices:
                        continue

                    choice = choices[0]

                    delta = choice.get("delta") or {}

                    # -------------------------------
                    # TEXT STREAMING
                    # -------------------------------

                    text = delta.get("content")

                    if isinstance(text, str) and text:

                        if text_block_index is None:

                            text_block_index = block_index

                            block_index += 1

                            yield sse_event(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": text_block_index,
                                    "content_block": {
                                        "type": "text",
                                        "text": ""
                                    }
                                }
                            )

                        yield sse_event(
                            "content_block_delta",
                            {
                                "type": "content_block_delta",
                                "index": text_block_index,
                                "delta": {
                                    "type": "text_delta",
                                    "text": text
                                }
                            }
                        )

                    # -------------------------------
                    # TOOL CALL STREAMING
                    # -------------------------------

                    for tool in delta.get("tool_calls", []):

                        tool_index = tool.get("index", 0)

                        state = tool_blocks.setdefault(
                            tool_index,
                            {
                                "id": None,
                                "name": "",
                                "arguments": "",
                                "block_index": None,
                                "started": False
                            }
                        )

                        if tool.get("id"):

                            state["id"] = tool["id"]

                        function = tool.get("function", {})

                        if function.get("name"):

                            state["name"] += function["name"]

                        arguments = function.get(
                            "arguments",
                            ""
                        )

                        if arguments:

                            state["arguments"] += arguments

                        # Start tool block when identity is known

                        if (
                            not state["started"]
                            and state["id"]
                            and state["name"]
                        ):

                            state["block_index"] = block_index

                            block_index += 1

                            state["started"] = True

                            yield sse_event(
                                "content_block_start",
                                {
                                    "type": "content_block_start",
                                    "index": state["block_index"],
                                    "content_block": {
                                        "type": "tool_use",
                                        "id": state["id"],
                                        "name": state["name"],
                                        "input": {}
                                    }
                                }
                            )

                            # Flush buffered arguments

                            if state["arguments"]:

                                yield sse_event(
                                    "content_block_delta",
                                    {
                                        "type": "content_block_delta",
                                        "index": state["block_index"],
                                        "delta": {
                                            "type": "input_json_delta",
                                            "partial_json": state["arguments"]
                                        }
                                    }
                                )

                                state["arguments"] = ""

                        elif state["started"] and arguments:

                            # Arguments received after tool start

                            yield sse_event(
                                "content_block_delta",
                                {
                                    "type": "content_block_delta",
                                    "index": state["block_index"],
                                    "delta": {
                                        "type": "input_json_delta",
                                        "partial_json": arguments
                                    }
                                }
                            )

                            # Prevent sending the same arguments twice

                            state["arguments"] = ""

                    # -------------------------------
                    # FINISH REASON
                    # -------------------------------

                    reason = choice.get("finish_reason")

                    if reason == "tool_calls":

                        stop_reason = "tool_use"

                    elif reason == "length":

                        stop_reason = "max_tokens"

                    elif reason == "stop":

                        stop_reason = "end_turn"

                # Close text block

                if text_block_index is not None:

                    yield sse_event(
                        "content_block_stop",
                        {
                            "type": "content_block_stop",
                            "index": text_block_index
                        }
                    )

                # Close tool blocks

                for state in tool_blocks.values():

                    if not state["started"]:
                        continue

                    yield sse_event(
                        "content_block_stop",
                        {
                            "type": "content_block_stop",
                            "index": state["block_index"]
                        }
                    )

                # Message delta

                yield sse_event(
                    "message_delta",
                    {
                        "type": "message_delta",
                        "delta": {
                            "stop_reason": stop_reason,
                            "stop_sequence": None
                        },
                        "usage": {
                            "output_tokens": output_tokens
                        }
                    }
                )

                # Message stop

                yield sse_event(
                    "message_stop",
                    {
                        "type": "message_stop"
                    }
                )

    except httpx.TimeoutException:

        logger.exception("NVIDIA streaming timeout")

        yield sse_event(
            "error",
            {
                "type": "error",
                "error": {
                    "type": "timeout_error",
                    "message": "NVIDIA request timed out"
                }
            }
        )

    except Exception as exc:

        logger.exception("Streaming error")

        yield sse_event(
            "error",
            {
                "type": "error",
                "error": {
                    "type": "api_error",
                    "message": str(exc)
                }
            }
        )


# ============================================================
# HEALTH CHECKS
# ============================================================

@app.get("/health")
@app.head("/health")
async def health():

    return {
        "status": "running",
        "gateway": "PEXXORAA Multi-Model Python Gateway",
        "default_model": DEFAULT_MODEL_ALIAS,
        "models": {
            "claude-nemotron": MODEL_ALIASES["claude-nemotron"],
            "claude-minimax": MODEL_ALIASES["claude-minimax"],
            "claude-kimi": MODEL_ALIASES["claude-haiku-4-5"]
        },
        "tool_support": True,
        "streaming": True,
        "image_input": True
    }


@app.get("/api/hello")
@app.head("/api/hello")
async def hello():

    return {
        "status": "connected",
        "message": "PEXXORAA Nemotron Gateway is online"
    }

async def nvidia_post_with_retry(
    client,
    headers,
    payload,
    max_attempts=4
):
    import asyncio

    retryable_statuses = {429, 500, 502, 503, 504}
    retryable_connection_errors = (
        httpx.ConnectError,
        httpx.ConnectTimeout,
        httpx.PoolTimeout,
    )

    for attempt in range(max_attempts):
        try:
            response = await client.post(
                NVIDIA_URL,
                headers=headers,
                json=payload
            )

        except retryable_connection_errors as exc:
            if attempt == max_attempts - 1:
                raise

            delay = min(2 ** attempt, 8)

            logger.warning(
                "NVIDIA connection failed: %s. Retry %s/%s in %s seconds",
                str(exc),
                attempt + 1,
                max_attempts - 1,
                delay
            )

            await asyncio.sleep(delay)
            continue

        if response.status_code not in retryable_statuses:
            return response

        if attempt == max_attempts - 1:
            return response

        delay = min(2 ** attempt, 8)

        logger.warning(
            "NVIDIA returned HTTP %s. Retry %s/%s in %s seconds",
            response.status_code,
            attempt + 1,
            max_attempts - 1,
            delay
        )

        await asyncio.sleep(delay)

    return response


# ============================================================
# ANTHROPIC MESSAGES ENDPOINT
# ============================================================

@app.post("/v1/messages")
async def messages(
    body: dict,
    authorization: str = Header(default=""),
    x_api_key: str = Header(default="", alias="x-api-key")
):

    # -------------------------------
    # AUTHENTICATION
    # -------------------------------

    authenticate(
        authorization,
        x_api_key
    )

    if not NVIDIA_API_KEY:

        raise HTTPException(
            status_code=500,
            detail="NVIDIA API key is not configured"
        )

    if not body.get("messages"):

        raise HTTPException(
            status_code=400,
            detail="Messages are required"
        )

    # -------------------------------
    # SAFE REQUEST DIAGNOSTICS
    # -------------------------------

    logger.info(
        "Incoming request keys: %s",
        list(body.keys())
    )

    logger.info(
        "Incoming message count: %s",
        len(body.get("messages", []))
    )

    logger.info(
        "Incoming content block types: %s",
        [
            block.get("type")
            for message in body.get("messages", [])
            if isinstance(message.get("content"), list)
            for block in message["content"]
            if isinstance(block, dict)
        ]
    )

    logger.info(
        "Incoming stream mode: %s",
        body.get("stream", False)
    )

    # -------------------------------
    # BUILD NVIDIA PAYLOAD
    # -------------------------------

    is_streaming = body.get("stream", False)

    upstream_model, client_model = resolve_model(body.get("model"))

    logger.info(
        "Selected model: %s -> %s",
        client_model,
        upstream_model
    )

    payload = make_nvidia_payload(
        body,
        stream=is_streaming,
        upstream_model=upstream_model
    )

    # -------------------------------
    # TRUE STREAMING MODE
    # -------------------------------

    if is_streaming:

        return StreamingResponse(
            stream_nvidia_response(payload, client_model),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no"
            }
        )

    # -------------------------------
    # NORMAL INFERENCE MODE
    # -------------------------------

    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Content-Type": "application/json"
    }

    try:

        async with httpx.AsyncClient(
            timeout=TIMEOUT
        ) as client:

            response = await nvidia_post_with_retry(
                client,
                headers,
                payload
            )

        # NVIDIA error

        if response.is_error:

            logger.error(
                "NVIDIA API error %s: %s",
                response.status_code,
                response.text
            )

            raise HTTPException(
                status_code=502,
                detail={
                    "message": "NVIDIA API request failed",
                    "upstream_status": response.status_code,
                    "upstream_error": response.text
                }
            )

        # Convert response

        try:

            data = response.json()

        except ValueError:

            logger.error(
                "NVIDIA returned invalid JSON: %s",
                response.text[:1000]
            )

            raise HTTPException(
                status_code=502,
                detail="NVIDIA returned invalid JSON"
            )

        return convert_response(data, client_model)

    except httpx.TimeoutException:

        logger.exception("NVIDIA API timeout")

        raise HTTPException(
            status_code=504,
            detail="NVIDIA API request timed out"
        )

    except httpx.RequestError:

        logger.exception("NVIDIA connection error")

        raise HTTPException(
            status_code=502,
            detail="Could not connect to NVIDIA API"
        )


# ============================================================
# END
# ============================================================
