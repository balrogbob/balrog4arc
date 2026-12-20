from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class Entry:
    day: date
    category: str
    cents: int
    note: str = ""

    @property
    def month(self):
        return f"{self.day.year}-{self.day.month}"
