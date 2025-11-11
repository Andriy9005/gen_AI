import os
from flask import Flask, request, jsonify
from flask import typing as flask_typing

from bll.sales_api import save_sales_to_local_disk

AUTH_TOKEN = os.environ.get("AUTH_TOKEN")
API_BASE_URL = "https://fake-api-vycpfa6oca-uc.a.run.app"

if not AUTH_TOKEN:
    print("AUTH_TOKEN environment variable must be set")

app = Flask(__name__)

@app.route("/ping", methods=["GET"])
def ping() -> flask_typing.ResponseReturnValue:
    return "ok", 200

@app.route("/whoami", methods=["GET"])
def whoami() -> flask_typing.ResponseReturnValue:
    # НЕ показуємо токен, лише факт наявності
    return {"auth_token_set": bool(AUTH_TOKEN)}, 200

@app.route("/", methods=["POST"])
def main() -> flask_typing.ResponseReturnValue:
    if not request.is_json:
        return jsonify({"message": "Expected application/json body"}), 400

    data = request.get_json(silent=True) or {}
    date = data.get("date")
    raw_dir = data.get("raw_dir")

    if not date:
        return jsonify({"message": "date parameter missed"}), 400
    if not AUTH_TOKEN:
        return jsonify({"message": "Server misconfiguration: AUTH_TOKEN is not set"}), 500

    try:
        app.logger.info("Starting save_sales_to_local_disk date=%s raw_dir=%s", date, raw_dir)
        saved_path = save_sales_to_local_disk(
            date=date,
            raw_dir=raw_dir,
            api_base_url=API_BASE_URL,
            auth_token=AUTH_TOKEN,
        )
        app.logger.info("Saved to: %s", saved_path)
        return jsonify({"message": "Data retrieved successfully from API", "saved_path": saved_path}), 201

    except Exception as e:
        # надрукуємо повний трейс у консолі й повернемо стислий опис у JSON
        app.logger.exception("Unhandled error in controller")
        return jsonify({"message": f"Unexpected error: {e.__class__.__name__}: {e}"}), 500

if __name__ == "__main__":
    # вимикаємо перезапускач для передбачуваної поведінки
    app.run(host="127.0.0.1", port=5051, debug=False, use_reloader=False)
