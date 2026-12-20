import unittest
from datetime import date

from ledger import Entry, monthly


class Monthly(unittest.TestCase):
    def test_sums_by_category(self):
        r = monthly([Entry(date(2026, 3, 1), "food", 1000), Entry(date(2026, 3, 9), "food", 250)])
        self.assertEqual(list(r.values()), [{"food": 1250}])


if __name__ == "__main__":
    unittest.main()
