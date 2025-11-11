"""
This file contains the controller that accepts command via HTTP
and triggers the business logic layer.
"""
import os
from flask import Flask, request, jsonify
from flask import typing as flask_typing

#from Lecture_2.ht_template.job1.bll.sales_api import save_sales_to_local_disk

AUTH_TOKEN = os.environ.get("AUTH_TOKEN")
if not AUTH_TOKEN:
    print("AUTH_TOKEN environment variable must be set")

API_BASE_URL = "https://fake-api-vycpfa6oca-uc.a.run.app"  # джерело

app = Flask(__name__)


@app.route('/', methods=['POST'])
def main() -> flask_typing.ResponseReturnValue:
    """
    Controller that accepts command via HTTP and triggers business logic layer.

    POST JSON body:
    {
      "date": "2022-08-09",
      "raw_dir": "/path/to/my_dir/raw/sales/2022-08-09"  # optional; якщо не подати — збережемо у ./data/raw/sales/<date>
    }
    """
    if not AUTH_TOKEN:
        return jsonify({"message": "Server misconfiguration: AUTH_TOKEN is not set"}), 500

    if not request.is_json:
        return jsonify({"message": "Expected application/json body"}), 400

    input_data: dict = request.get_json(silent=True) or {}

    date = input_data.get("date")
    raw_dir = input_data.get("raw_dir")

    if not date:
        return jsonify({"message": "date parameter is required (YYYY-MM-DD)"}), 400

    try:
        saved_path = save_sales_to_local_disk(
            date=date,
            raw_dir=raw_dir,
            api_base_url=API_BASE_URL,
            auth_token=AUTH_TOKEN,
        )
    except ValueError as ve:
        return jsonify({"message": str(ve)}), 400
    except FileNotFoundError as fe:
        return jsonify({"message": str(fe)}), 404
    except PermissionError as pe:
        return jsonify({"message": f"Filesystem permission error: {pe}"}), 500
    except Exception as e:
        return jsonify({"message": f"Unexpected error: {e}"}), 500

    return jsonify({
        "message": "Data retrieved successfully from API",
        "saved_path": saved_path
    }), 201


if __name__ == "__main__":
    # Можна змінити host/port за потреби
    app.run(debug=True, host="127.0.0.1", port=5051)

#if __name__ == "__main__":
#    app.run(debug=True, host="localhost", port=8081)