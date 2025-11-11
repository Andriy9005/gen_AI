import os
import json
import shutil
from pathlib import Path
from typing import Optional
from flask import Flask, request, jsonify
from flask import typing as flask_typing
from fastavro import writer, parse_schema

app = Flask(__name__)

def _ensure_clean_dir(path: Path):
    """Створює порожню директорію — якщо існувала, очищає."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)

def _load_json_files(raw_dir: Path):
    """Завантажує всі JSON-файли з raw-директорії."""
    json_files = sorted(raw_dir.glob("sales_*.json"))
    all_data = []
    for file in json_files:
        with open(file, "r", encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict):
            rows = payload.get("data") or payload.get("results") or payload
        else:
            rows = payload
        if isinstance(rows, list):
            all_data.extend(rows)
    return all_data

def _infer_avro_schema(records: list) -> dict:
    """Автоматично створює Avro-схему з першого запису."""
    if not records:
        raise ValueError("No data to infer schema.")
    first = records[0]
    fields = []
    for k, v in first.items():
        if isinstance(v, bool):
            typ = "boolean"
        elif isinstance(v, int):
            typ = "long"
        elif isinstance(v, float):
            typ = "double"
        else:
            typ = "string"
        fields.append({"name": k, "type": ["null", typ], "default": None})
    schema = {
        "type": "record",
        "name": "SalesRecord",
        "fields": fields,
    }
    return schema

@app.route("/", methods=["POST"])
def convert_json_to_avro() -> flask_typing.ResponseReturnValue:
    """Приймає raw_dir та stg_dir, перетворює JSON у Avro."""
    if not request.is_json:
        return jsonify({"message": "Expected application/json body"}), 400
    data = request.get_json(silent=True) or {}
    raw_dir = data.get("raw_dir")
    stg_dir = data.get("stg_dir")

    if not raw_dir or not stg_dir:
        return jsonify({"message": "Parameters 'raw_dir' and 'stg_dir' are required"}), 400

    raw_path = Path(raw_dir)
    stg_path = Path(stg_dir)

    if not raw_path.exists():
        return jsonify({"message": f"raw_dir not found: {raw_path}"}), 404

    try:
        _ensure_clean_dir(stg_path)

        records = _load_json_files(raw_path)
        if not records:
            return jsonify({"message": "No JSON data found in raw_dir"}), 400

        schema = _infer_avro_schema(records)
        parsed_schema = parse_schema(schema)

        avro_file = stg_path / "sales_data.avro"
        with open(avro_file, "wb") as out:
            writer(out, parsed_schema, records)

        return jsonify({
            "message": "Data successfully converted to Avro",
            "records_saved": len(records),
            "output_file": str(avro_file.resolve())
        }), 201

    except Exception as e:
        app.logger.exception("Conversion error")
        return jsonify({"message": f"Unexpected error: {e.__class__.__name__}: {e}"}), 500

if __name__ == "__main__":
    print("URL MAP:", app.url_map)
    app.run(host="127.0.0.1", port=5052, debug=False, use_reloader=False)
