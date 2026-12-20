import csv
from datetime import date

from .model import Entry


def parse_amount(text):
    return int(float(text) * 100)


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [Entry(date.fromisoformat(r["date"]), r["category"].strip(), parse_amount(r["amount"]), r.get("note") or "") for r in csv.DictReader(f)]
