# Twiggy Genie

Twiggy is a food delivery app in six cities. A user can request food in an MCP-capable assistant or Genie chat with constraints such as “spicy under ₹300, arriving within 30 minutes, no peanuts, vegetarian,” and Twiggy Genie is the implementation of that experience. It uses the supplied 120-restaurant / 3,000-dish dataset and includes a FastAPI commerce API, an authenticated Streamable HTTP MCP server, a browser chat with a live cart and readable redacted tool trace, and a reproducible intent evaluator. The commerce layer uses Supabase PostgreSQL when `DATABASE_URL` is set and falls back to local SQLite for development and tests. Genie uses its deterministic local router by default and does not require an LLM API key.

## Run locally

Python 3.11+ is supported (tested here with Python 3.13).

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open <http://localhost:8000>. Create an account or start a test session. Copy `.env.example` to `.env`. For Supabase PostgreSQL, paste the database connection string into `DATABASE_URL`; keep it secret. In Supabase, open **Connect** to get the URI; use the Transaction pooler for Vercel/serverless deployments. If `DATABASE_URL` is empty, the app uses SQLite at `data/twiggy.sqlite`; `TWIGGY_DB_PATH` changes that local path. Tables are initialized automatically.

Public Vercel deployment: <https://india-ai-open-twiggy-komal.vercel.app/>. `localhost` is only reachable from the machine running the local app.

### Vercel environment

Configure the app's database once in **Vercel → Project → Settings → Environment Variables**. In Supabase, open **Connect** and copy the **Transaction pooler** URI for serverless use. Set `DATABASE_URL` to that URI for Production (and Preview if preview deployments are used), then redeploy. The app disables psycopg's automatic prepared statements for compatibility with Supabase's transaction pooler. The SQLite fallback is for local development; it is not persistent storage for Vercel serverless instances. If signup or **Start a test session** returns a server error, check the Vercel function logs and confirm `DATABASE_URL` is valid.

Testers create their own Twiggy account or use the test-session button; they do not enter Supabase credentials. The `DATABASE_URL` belongs only in Vercel's server-side environment settings and must never be committed. Set `GEMINI_API_KEY` in the same way only if enabling the Gemini router or voice features.

To opt in to Genie’s Gemini/LangGraph agent, set `GENIE_ROUTER=gemini` and `GEMINI_API_KEY` from Google AI Studio. `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite`. Merely setting a Gemini key does not switch the router away from deterministic local mode. Both routers call the same authenticated MCP tools and cannot place orders; order placement still requires preview and explicit confirmation.

Genie supports multi-turn cart edits such as changing an item quantity, swapping a dish, removing a named item, and excluding specific dishes from a request. It asks a concise clarifying question for vague requests and returns a preview for non-empty carts after changes. It never places an order until the user explicitly confirms with “yes”. After placement, the chat follows an authenticated SSE order-status stream and pushes lifecycle updates into the conversation.
When asked for “my usual” or “your usual,” Genie checks only the authenticated user’s own past orders, prefers their most frequently ordered currently available dish at the named restaurant, rechecks current diet/allergen rules, and previews the cart for explicit confirmation.
Genie supports hands-free Hinglish voice chat. Click **Start live voice**, speak naturally, and Genie streams speech recognition and spoken replies; keep talking to refine the cart and say “yes” to confirm. Voice turns go through the same authenticated Genie chat and MCP commerce tools, so order previews, dietary/allergen checks, and explicit confirmation still apply. Live transcription uses `GEMINI_LIVE_AUDIO_MODEL` (`gemini-transcribe-live-1` by default); low-latency Hinglish replies stream from `GEMINI_LIVE_SPEECH_MODEL` (`gemini-live-1`) using `GEMINI_TTS_VOICE` (`Kore`) and `GEMINI_TTS_LANGUAGE_CODE` (`hi-IN`). The non-streaming transcription endpoint uses the low-latency multimodal `GEMINI_AUDIO_MODEL` (`gemini-3.5-flash-lite`); standalone `/api/voice/speak` uses `GEMINI_TTS_MODEL` (`gemini-3.8-flash-lite-tts`). Configure `GEMINI_API_KEY` on the server; it is never sent to the browser. Voice requests require authentication, and live input streams mono 16 kHz PCM audio.

Docker is also supported:

```sh
docker compose up --build
```

## Authentication and test access

There are no shared demo credentials or pre-seeded user accounts. In Genie, choose **Create account** to sign up with `email`, `password`, `city`, `diet`, `allergens`, and optional `budget` / `address` (default budget: ₹500), or choose **Start a test session instead** for a fresh test profile. Sign in via `POST /api/auth/login`. Authentication returns a bearer token. In Genie, the profile form can update the city, address, diet, allergens, and budget; every cart and order is scoped to the authenticated user.

For local API tests, mint a fresh user/token for a profile:

```sh
curl -X POST http://localhost:8000/api/eval/token \
  -H "Content-Type: application/json" \
  -d '{"diet":"veg","allergens":["peanut"],"city":"Bengaluru","budget":500}'
```

The response is `{"token":"..."}`. Send it as `Authorization: Bearer <token>` to the REST API or MCP endpoint. Supported cities are Bengaluru, Mumbai, Delhi, Hyderabad, Chennai, and Pune. Diets are `veg`, `jain`, `eggetarian`, and `nonveg`.

## Feature status

| Requirement | Status |
| --- | --- |
| M1 — Authentication and per-user profiles, carts, and orders | Implemented |
| M2 — Filtered commerce API, ETA calculation, and simulated order lifecycle | Implemented |
| M3 — Authenticated MCP tools with typed schemas and expiring order confirmation | Implemented |
| M4 — Genie chat, cart edits, clarifications, preview, and explicit confirmation | Implemented |
| M5 — Server-side diet, allergen, budget, restaurant-open, and catalogue-data guardrails | Implemented |
| M6 — End-to-end sample-intent evaluator with success, safety, tool-call, latency, and cost metrics | Implemented |
| G1 — Streaming replies with a readable redacted tool-call trace | Implemented |
| G2 — Preference memory from the authenticated user's past orders | Implemented |
| G3 — Live order lifecycle updates pushed into chat over SSE | Implemented |
| Voice — Live Hinglish speech input and spoken replies, with the existing confirmation flow | Implemented |

The evaluator currently reports results for 40 intents; see [Evals and tests](#evals-and-tests) for the measured results and known failed intent IDs.

## AI usage log

| Flow | Model/provider | When it is used |
| --- | --- | --- |
| Genie natural-language interpretation | Deterministic local router by default; optional Gemini/LangGraph using `GEMINI_MODEL` (`gemini-3.5-flash-lite` by default) | Gemini is called only when `GENIE_ROUTER=gemini` is explicitly configured. |
| Live speech recognition | Google Gemini Live, configured by `GEMINI_LIVE_AUDIO_MODEL` (`gemini-transcribe-live-1` by default) | Only during an authenticated live voice session. |
| Live spoken replies | Google Gemini Live, configured by `GEMINI_LIVE_SPEECH_MODEL` (`gemini-live-1` by default) | Only when Genie responds during an authenticated live voice session. |
| Standalone transcription and speech | Google Gemini, configured by `GEMINI_AUDIO_MODEL` and `GEMINI_TTS_MODEL` | Only when the corresponding authenticated voice endpoint is called. |
| Intent evaluation | Deterministic local router | The evaluator makes no Gemini calls; the latest 40-intent run estimated **$0.00** model cost. |

Gemini requests require a server-side `GEMINI_API_KEY` and may incur provider charges. The key is not sent to the browser. The app does not persist an application-side log of provider token usage or charges; evaluation cost is an estimate for the deterministic run, not a runtime billing report.

## MCP

The MCP Streamable HTTP endpoint is `http://localhost:8000/mcp`. It requires a valid Twiggy bearer token. Example remote MCP client configuration:

```json
{
  "mcpServers": {
    "twiggy": {
      "url": "http://localhost:8000/mcp",
      "headers": {
        "Authorization": "Bearer YOUR_TEST_TOKEN"
      }
    }
  }
}
```

For browser-based local clients such as MCP Inspector, loopback origins (`localhost` and `127.0.0.1`) are allowed for MCP CORS preflight. The India AI Open submission origin (`https://indiaaiopen.acciojob.com`) is also allowed; bearer tokens are still required on authenticated API and MCP requests.

Tools: `search_restaurants`, `get_menu`, `add_to_cart`, `view_cart`, `set_cart_quantity`, `preview_order`, `place_order`, `track_order`, and `cancel_order`. Tool arguments and structured results are typed. Restaurant descriptions are never exposed as tool instructions or included in tool results.

`preview_order` creates a random confirmation id bound to the current user's exact cart and expires after five minutes. `place_order` checks the owner, expiry, one-time-use status, and cart hash/total again. Orders above ₹2,000 also require `confirm_over_2000: true`. Diet, allergen, location, and closed-restaurant rules are checked server-side at add and place time.

## REST API

The OpenAPI document is at `/docs`. Main routes:

- `POST /api/auth/signup`, `POST /api/auth/login`, `POST /api/eval/token`
- `GET/PATCH /api/profile`
- `GET /api/restaurants` (query, cuisine, vegetarian-only, maximum item price, minimum rating, maximum ETA; up to 120 results)
- `GET /api/restaurants/{id}/menu`
- `GET /api/cart`, `POST /api/cart/items`, `DELETE /api/cart/items/{dish_id}`
- `POST /api/orders/preview`, `POST /api/orders`, `GET /api/orders`, `GET /api/orders/{id}`, `GET /api/orders/{id}/stream` (SSE lifecycle updates), `POST /api/orders/{id}/cancel`
- `POST /api/chat` and `POST /api/chat/stream` (Server-Sent Events with readable, redacted tool-trace events followed by the final reply)
- `/api/voice/live` (authenticated WebSocket for real-time PCM transcription and spoken Genie turns), `POST /api/voice/transcribe` (authenticated raw audio upload), and `POST /api/voice/speak` (authenticated text-to-WAV audio)

ETA is dish preparation time plus Haversine travel time at an estimated 25 km/h. Profiles with no coordinates use the city center as the delivery origin. The simulator advances eligible orders through `PLACED → ACCEPTED → PREPARING → OUT_FOR_DELIVERY → DELIVERED`, one state every 15 seconds. Closed restaurants reject cart additions and orders are checked again at preview and placement. Cancellation is allowed only while `PLACED` or `ACCEPTED`.

## Evals and tests

Run the API/guardrail tests and the end-to-end sample-intent evaluator:

```powershell
python -m pytest -q
python scripts/evaluate.py --limit 40
```

The evaluator runs 25–40 supplied intents end to end through the authenticated HTTP chat API. It reports task success, failed expected constraints (with per-intent names), diet/allergen safety violations, average MCP tool calls, mean request latency, and estimated model cost. It deliberately runs the deterministic router so evals are reproducible and incur no Gemini charges; runtime chat uses Gemini/LangGraph only when `GENIE_ROUTER=gemini` is explicitly selected.

### Latest deterministic evaluation (40 supplied intents)

Run with `python scripts/evaluate.py --limit 40`: **35/40** tasks succeeded (87.5%), **5** expected-constraint checks failed, **0** diet/allergen safety violations, **11.93** average tool calls, **12.8 ms** average request latency, and **$0.00** estimated model cost. Failed intent IDs: 5, 15, 20, 29, and 34. The JSON output lists each failed constraint. This deterministic evaluation disables Gemini so results are repeatable and incur no API charges; latency is environment-dependent.

## Security and behavior notes

- Authentication tokens are random 256-bit values; only SHA-256 token digests are stored. Passwords use salted PBKDF2-HMAC-SHA256.
- Allergen and diet filtering is an invariant of the commerce service, not an agent instruction. A cart is scoped to one user and may contain items from multiple restaurants; Genie searches eligible restaurants throughout the user's city and keeps existing cart items when adding from another restaurant.
- Every order requires an unexpired preview id, and high-value orders require the additional explicit confirmation flag.
- Dataset descriptions are omitted from MCP and Genie tool results to prevent data-embedded prompt instructions from being treated as control text.
- Chat sessions are in-memory and are intended for a single-process demo. Commerce data persists in Supabase PostgreSQL when configured, otherwise SQLite is used locally.
