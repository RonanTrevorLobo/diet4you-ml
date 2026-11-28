"""Small web API so the Diet4You React UI can call the ML models.  Owner: Rinku Seervi.

Run:   python -m src.api          (then open http://localhost:5001 in your browser)

Endpoints
  GET  /api/health
  POST /api/recommend   {"goal": "Muscle Gain", "ingredients": ["paneer"], "max_time": 40, "top_n": 5}
  POST /api/analyse     {"ingredients": ["paneer", "spinach"], "time_min": 30}
  GET  /api/similar?dish=Hot tea&k=5

The existing Express server (port 3000) or the React app (port 5173) can call
this service; see docs/ui_integration.md.
"""
from flask import Flask, jsonify, request, send_file

from src import config as C
from src.predict import analyse_ingredients
from src.recommender import Recommender

app = Flask(__name__)
_rec = None


def recommender() -> Recommender:
    global _rec
    if _rec is None:
        _rec = Recommender()
    return _rec


@app.after_request
def allow_local_frontends(resp):
    """Let the Vite dev server (5173) and Express (3000) call us from the browser."""
    origin = request.headers.get("Origin", "")
    if origin in ("http://localhost:5173", "http://localhost:3000"):
        resp.headers["Access-Control-Allow-Origin"] = origin
        resp.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return resp


def _bad(message, code=400):
    return jsonify({"error": message}), code


@app.get("/")
def demo_page():
    """A simple web page: type ingredients, see picks."""
    return send_file(C.ROOT / "src" / "demo.html")


@app.get("/api/health")
def health():
    return jsonify({"status": "up", "goals": C.GOALS})


@app.post("/api/recommend")
def recommend():
    body = request.get_json(silent=True) or {}
    ingredients = body.get("ingredients") or []
    if not isinstance(ingredients, list):
        return _bad("ingredients must be a list of strings")
    try:
        out = recommender().recommend(
            goal=body.get("goal"), ingredients=ingredients,
            max_time=body.get("max_time"), max_calories=body.get("max_calories"),
            top_n=int(body.get("top_n", 5)))
    except ValueError as e:
        return _bad(str(e))
    return jsonify({"results": out.to_dict(orient="records")})


@app.post("/api/analyse")
def analyse():
    body = request.get_json(silent=True) or {}
    ingredients = body.get("ingredients") or []
    if not isinstance(ingredients, list) or not ingredients:
        return _bad("ingredients must be a non-empty list of strings")
    return jsonify(analyse_ingredients(ingredients, body.get("time_min", 30)))


@app.get("/api/similar")
def similar():
    dish = request.args.get("dish", "")
    if not dish:
        return _bad("dish query parameter is required")
    try:
        base, out = recommender().similar_dishes(dish, k=int(request.args.get("k", 5)))
    except KeyError as e:
        return _bad(str(e.args[0]), 404)
    return jsonify({"dish": base, "similar": out.to_dict(orient="records")})


if __name__ == "__main__":
    app.run(port=5001, debug=False)
