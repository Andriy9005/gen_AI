import json, glob, os

# Шлях до каталогу з файлами
path = r".\data\raw\sales\2022-08-09"

files = sorted(glob.glob(os.path.join(path, "sales_2022-08-09*.json")))

total = 0
for fp in files:
    with open(fp, "r", encoding="utf-8") as f:
        data = json.load(f)

        # Якщо API повертає список
        if isinstance(data, list):
            n = len(data)
            items = data
        # Якщо API повертає словник (наприклад {"data": [...]} або {"results": [...]})
        elif isinstance(data, dict):
            items = data.get("data") or data.get("results") or []
            n = len(items) if isinstance(items, list) else 1
        else:
            n = 0
            items = []

        print(f"{os.path.basename(fp)} → {n} записів")
        total += n

print(f"\nЗагальна кількість записів: {total}")
