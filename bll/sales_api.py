# bll/sales_api.py
import json
import shutil
import datetime as dt
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests

__all__ = ["save_sales_to_local_disk"]


# ---------- helpers ----------
def _validate_date(date_str: str) -> None:
    try:
        dt.datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        raise ValueError("date must be in format YYYY-MM-DD")


def _ensure_clean_dir(path: Path) -> None:
    """Створює порожню директорію — якщо існувала, ОЧИЩАЄ."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _build_default_raw_dir(date: str) -> Path:
    """data/raw/sales/<date>"""
    return Path("data") / "raw" / "sales" / date


def _api_get_sales_page(
    date: str,
    page: int,
    api_base_url: str,
    auth_token: str,
    timeout_s: int = 20,
) -> Tuple[Optional[Any], str]:
    """
    Повертає (payload, final_url) для ОДНІЄЇ сторінки або (None, url) якщо сторінок більше немає.
    """
    url = f"{api_base_url.rstrip('/')}/sales"
    headers = {
        "Authorization": auth_token,          # важливо: без 'Bearer '
        "Accept": "application/json",
        "User-Agent": "sales-ingestor/1.0",
    }
    params = {"date": date, "page": page}

    try:
        resp = requests.get(url, headers=headers, params=params, timeout=timeout_s)
    except requests.RequestException as re:
        raise RuntimeError(f"Network error calling upstream API: {re}")

    # типові кейси API
    if resp.status_code == 401:
        raise PermissionError("Unauthorized: invalid or missing AUTH_TOKEN when calling upstream API")
    if resp.status_code in (404,):
        # часто 404 означає “сторінок більше немає”
        return None, resp.url
    if resp.status_code == 400:
        # хочемо бачити текст помилки для налаштування параметрів
        raise RuntimeError(f"Upstream API error HTTP 400: {resp.text[:300].replace(chr(10),' ')}")
    if not resp.ok:
        raise RuntimeError(f"Upstream API error HTTP {resp.status_code}: {resp.text[:300]}")

    try:
        data = resp.json()
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Invalid JSON from upstream API: {e}")

    return data, resp.url


# ---------- main ----------
def save_sales_to_local_disk(
    date: str,
    raw_dir: Optional[str],
    api_base_url: str,
    auth_token: str,
) -> str:
    """
    Завантажує всі сторінки продажів за 'date' з API та зберігає їх у raw-директорію.
    Ідемпотентно: перед записом очищає raw_dir.
    Повертає абсолютний шлях до першого збереженого JSON-файла.
    """
    if not auth_token:
        raise ValueError("AUTH_TOKEN is required")
    _validate_date(date)

    out_dir = Path(raw_dir) if raw_dir else _build_default_raw_dir(date)
    _ensure_clean_dir(out_dir)

    page = 1
    saved_files: List[str] = []
    last_url: Optional[str] = None

    while True:
        payload, last_url = _api_get_sales_page(
            date=date,
            page=page,
            api_base_url=api_base_url,
            auth_token=auth_token,
        )
        if payload is None:
            break

        # нормалізуємо у список для raw-зберігання (може прийти list або dict)
        rows = payload if isinstance(payload, list) else (payload.get("data") or payload.get("results") or payload)
        if isinstance(rows, dict):
            # якщо це один об'єкт — збережемо як список із одного елемента (raw-уніфікація)
            rows = [rows]

        out_file = out_dir / f"sales_{date}_{page}.json"
        with out_file.open("w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)

        saved_files.append(str(out_file.resolve()))
        page += 1

        # якщо API віддає порожню сторінку — зупиняємось
        if isinstance(rows, list) and len(rows) == 0:
            break

    if not saved_files:
        raise FileNotFoundError(f"No sales data returned for date {date} (url={last_url})")

    # metadata.json
    meta = {
        "source_url": last_url,
        "fetched_at_utc": dt.datetime.utcnow().isoformat(timespec="seconds") + "Z",
        "schema": "raw",
        "date": date,
        "pages_saved": len(saved_files),
        "files": saved_files,
    }
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # як saved_path повертаємо перший файл (зручно для подальшої обробки)
    return saved_files[0]
