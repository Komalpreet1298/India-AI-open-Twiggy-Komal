# Architecture

## System diagram

```mermaid
flowchart LR
    browser["Genie browser UI"]
    external["Claude / Cursor / MCP Inspector"]
    api["FastAPI REST + chat API"]
    mcp["MCP Streamable HTTP + auth boundary"]
    agent["Genie agent"]
    tools["Shared typed MCP tools"]
    commerce["Commerce service + guardrails"]
    catalog["JSON catalogue and eval intents"]
    db["Supabase PostgreSQL or local SQLite"]
    simulator["Order lifecycle simulator"]
    gemini["Optional Gemini intent model"]
    live["Gemini Live speech APIs"]

    browser <-->|"REST, SSE, WebSocket"| api
    external <-->|"MCP + bearer token"| mcp
    api --> agent
    api --> commerce
    agent --> tools
    mcp --> tools
    tools --> commerce
    commerce --> catalog
    commerce <-->|"users, carts, confirmations, orders"| db
    simulator --> commerce
    agent -.->|"only when explicitly enabled"| gemini
    api -.->|"authenticated live voice only"| live
```

## Components

- `app/commerce.py` owns the PostgreSQL/SQLite schema, auth/profile operations, dataset catalogue, ETA calculation, filtering, cart mutations, confirmation tokens, order lifecycle, and simulator transition logic.
- `app/main.py` exposes those operations as FastAPI routes and serves the browser app. Both REST and Genie call the same commerce functions.
- `app/mcp_server.py` registers the required MCP tools through the official Python MCP SDK. An ASGI boundary validates the bearer token and attaches the corresponding user to request-local context before tool execution.
- `app/agent.py` turns natural-language requests into in-process calls to the registered MCP tools. Deterministic parsing and ranking are the default and require no model credentials; Gemini/LangGraph is an explicit opt-in. It has explicit session state for clarification, cart edits, and confirmation. The chat stream sends the final answer, cart, and a redacted readable summary of tool calls.
- `web/index.html` is a dependency-free chat UI that reads streamed replies and tool traces, reflects the live cart, and supports authenticated live voice.
- `scripts/evaluate.py` runs the supplied intent cases through the HTTP chat endpoint and checks their stated constraints.

## Data model

Commerce data is stored in the `users`, `access_tokens`, `carts`, `confirmations`, and `orders` tables. Restaurant and dish catalogue records, along with sample evaluation intents, remain in the JSON files under `data/`; they are not relational tables.

| Table | Key fields and relationships |
| --- | --- |
| `users` | `id` primary key; unique optional `email`; password hash; diet, allergens, city, budget, address, and optional coordinates. |
| `access_tokens` | `token_hash` primary key; `user_id` references `users.id`; token expiry. |
| `carts` | Composite primary key (`user_id`, `dish_id`); `user_id` references `users.id`; stores quantity. Dish details are resolved from the JSON catalogue. |
| `confirmations` | `id` primary key; `user_id` references `users.id`; binds a cart hash and total to an expiry and one-time-use flag. |
| `orders` | `id` primary key; `user_id` references `users.id`; stores order item snapshots, total, lifecycle status, and timestamps. |

Each user owns their tokens, cart lines, confirmations, and orders. Deleting a user cascades to those records. The same schema is initialized in local SQLite or the configured PostgreSQL database.

## Trust boundaries and order safety

The authenticated user profile is the authority for diet and allergens. The service filters menu/search results and independently rechecks each dish when adding it and placing an order. Restaurant descriptions never cross into tool outputs. Tool output is treated as untrusted catalogue data, not instructions.

Preview ids are generated with a cryptographic random source and stored against the user id, a canonical hash of cart lines, total, expiry, and used state. Placement is rejected if any binding no longer matches. The confirmation is one-time-use. The Genie does not call place-order while constructing a preview; only a later affirmative turn can reach that operation. A total above ₹2,000 triggers a second affirmative turn and a separate server-side flag.

The order simulator is a lightweight periodic worker in the FastAPI lifespan. Set `DATABASE_URL` to use Supabase PostgreSQL; SQLite remains a local/test fallback. Run a single app worker when using this simulator. A multi-worker deployment should replace it with a shared queue/worker.

## Deliberate trade-offs

Genie's default deterministic parser and ranking make the project work without model credentials and keep policy decisions reviewable. This is not equivalent to the language coverage of a production LLM. Gemini can be explicitly selected as an intent interpreter, but it must only propose typed tool calls; `commerce.py` remains authoritative for safety, confirmation, ownership, and orderability.

The no-coordinate fallback uses the city center, and travel uses a fixed estimated speed. Production ETA would use a validated delivery address and routing provider. Sessions are in process memory; commerce and user data persist in Supabase PostgreSQL when configured, otherwise SQLite is used for local development.
