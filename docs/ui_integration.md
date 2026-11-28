# Connecting the ML engine to the Eat Desi, Move Faster UI

The React app (port 5173) and Express server (port 3000) from our FSD project stay as they are.
The ML engine runs as a separate Python service on **port 5001**.

```
React UI (5173) ──▶ Express (3000) ──▶ MongoDB
      │
      └──────────────▶ Flask ML API (5001): recommend / analyse / similar
```

| UI screen | Call | Body | Returns |
|---|---|---|---|
| Chef AI: "Use my pantry" | `POST /api/recommend` | `{"goal":"Muscle Gain","ingredients":["paneer","onion"],"max_time":40,"top_n":5}` | ranked dishes with `missing` ingredients |
| Add Recipe: "estimate nutrition" | `POST /api/analyse` | `{"ingredients":["paneer","spinach"],"time_min":30}` | `predicted_goal`, `goal_probabilities`, `estimated_calories` |
| Recipe sheet: "More like this" | `GET /api/similar?dish=Paneer curry&k=5` | none | similar dishes |

Example from `client/src/api.ts`:

```ts
const ML = "http://localhost:5001";
export const mlRecommend = (body: object) =>
  fetch(`${ML}/api/recommend`, { method: "POST",
    headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) })
    .then(r => r.json());
```

CORS is already allowed for `http://localhost:5173` and `http://localhost:3000`.
Status: the API and models are working; wiring these three calls into the screens is the next milestone.
