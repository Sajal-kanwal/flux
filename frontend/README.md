# Flux dashboard

The Flux frontend displays predictions, class probabilities, inference latency, and service metrics. It uses the Next.js App Router, TypeScript, React, and Tailwind CSS. Pinned package versions are Next.js 16.2.6 and React 19.2.4.

## Run locally

Use Node.js 20.9 or newer and npm. From the repository root:

```bash
cd frontend
npm ci
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

| Route | Source | Purpose |
| --- | --- | --- |
| `/` | [app/page.tsx](app/page.tsx) | Overview and latest prediction |
| `/terminal` | [app/terminal/page.tsx](app/terminal/page.tsx) | History, probability/latency displays, buffer reset |

## Connect to the model

After training a compatible checkpoint, start FastAPI from the **repository root** in another terminal:

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Supply synthetic ticks from a third terminal:

```bash
python scripts/feed_ticks.py --interval 0.1 --limit 1000
```

See the [inference guide](../docs/inference.md) for checkpoint prerequisites. Starting the frontend does not train or start the model, collect exchange data, or feed features to the API.

Both pages define `API = 'http://localhost:8000'` in their source. There is no implemented `NEXT_PUBLIC_API_URL` setting. They poll `/metrics` every three seconds and subscribe to `/stream` via Server-Sent Events. The terminal can call `POST /reset` to clear the inference buffer.

When disconnected, the pages generate random demo predictions. These are UI demonstrations, not model outputs. Check connection state and backend `/status` before interpreting predictions. Some dashboard content is static presentation data. The backend also has an SSE delivery issue once history reaches 500 entries; see [limitations](../docs/limitations.md#serving-and-dashboard).

## Check and build

```bash
npm run lint
npm run build
npm run start
```

`npm run start` serves a completed production build. Shared styles live in [app/globals.css](app/globals.css); root metadata and Google Fonts links are in [app/layout.tsx](app/layout.tsx).

For remote hosting, replace or configure the API address in both pages. A browser interprets `localhost` as the viewer's machine. An HTTPS frontend also needs a reachable HTTPS API, appropriate CORS settings, and an SSE-capable connection. The repository does not include a verified hosted deployment configuration.

Return to the [Flux README](../README.md) for architecture, training, results, and the documentation index.
