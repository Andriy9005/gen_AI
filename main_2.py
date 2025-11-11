# main_2.py
import os
from pathlib import Path
from flask import Flask, request, jsonify
from flask import typing as flask_typing

import bll.sales_api as sales_api  # уникаємо конфлікту імен

AUTH_TOKEN = os.environ.get("AUTH_TOKEN")
API_BASE_URL = "https://fake-api-vycpfa6oca-uc.a.run.app"

app = Flask(__name__)


@app.route("/ping", methods=["GET"])
def ping() -> flask_typing.ResponseReturnValue:
    return "ok", 200


@app.route("/whoami", methods=["GET"])
def whoami() -> flask_typing.ResponseReturnValue:
    return {"auth_token_set": bool(AUTH_TOKEN)}, 200


@app.route("/", methods=["POST"])
def root_post() -> flask_typing.ResponseReturnValue:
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
        saved_path = sales_api.save_sales_to_local_disk(
            date=date,
            raw_dir=raw_dir,
            api_base_url=API_BASE_URL,
            auth_token=AUTH_TOKEN,
        )

        # коротка статистика з першого файла
        try:
            import json
            with open(saved_path, "r", encoding="utf-8") as f:
                first_payload = json.load(f)
            rows = len(first_payload) if isinstance(first_payload, list) else None
        except Exception:
            rows = None

        # якщо є metadata.json — повернемо ще й pages_saved
        meta_path = Path(saved_path).parent / "metadata.json"
        pages_saved = None
        if meta_path.exists():
            try:
                import json
                with meta_path.open("r", encoding="utf-8") as mf:
                    meta = json.load(mf)
                    pages_saved = meta.get("pages_saved")
            except Exception:
                pages_saved = None

        return jsonify({
            "message": "Data retrieved successfully from API",
            "saved_path": saved_path,
            "rows_in_first_file": rows,
            "pages_saved": pages_saved
        }), 201

    except Exception as e:
        app.logger.exception("Unhandled error")
        return jsonify({"message": f"Unexpected error: {e.__class__.__name__}: {e}"}), 500


if __name__ == "__main__":
    print("URL MAP:", app.url_map)
    app.run(host="127.0.0.1", port=5051, debug=False, use_reloader=False)
