import contextlib, io, os, tempfile, unittest
from datetime import date
from ledger import Entry, load, monthly, render
from ledger.__main__ import main

def run(csv, *args):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.csv"); open(p, "w", encoding="utf-8").write("date,category,amount,note\n" + csv); o, e = io.StringIO(), io.StringIO(); code = 0
        with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
            try: code = main([p, *args]) or 0
            except SystemExit as x: code = x.code
        return o.getvalue(), e.getvalue(), code

class Hidden(unittest.TestCase):
    def test_cents_exact(self): self.assertIn("19.99", run("2026-01-05,food,19.99,\n")[0]); self.assertIn("1.15", run("2026-01-05,food,1.15,\n")[0])
    def test_negative(self): self.assertIn("-5.25", run("2026-01-05,food,-5.25,\n")[0]); self.assertIn("-0.50", run("2026-01-05,food,-0.50,\n")[0])
    def test_month_order(self):
        o = run("2026-10-01,food,1,\n2026-02-01,food,2,\n2025-12-01,food,3,\n")[0]; at = [o.index(m) for m in ("2025-12", "2026-02", "2026-10")]; self.assertEqual(at, sorted(at))
    def test_budget_over(self):
        o, e, c = run("2026-01-05,food,120.50,\n2026-01-06,fun,10,\n", "--budget", "food=100", "--budget", "fun=50"); food = [l for l in o.splitlines() if "food" in l][0]; fun = [l for l in o.splitlines() if "fun" in l][0]; self.assertIn("OVER by 20.50", food); self.assertNotIn("OVER", fun)
    def test_budget_equal_is_fine(self): self.assertNotIn("OVER", run("2026-01-05,food,100,\n", "--budget", "food=100")[0])
    def test_budget_bad(self):
        for b in ("food", "food=abc", "=5"): self.assertEqual(run("2026-01-05,food,1,\n", "--budget", b)[2], 2, b)
    def test_category_filter(self): o = run("2026-01-05,food,1,\n2026-01-06,fun,10,\n", "--category", "fun")[0]; self.assertNotIn("food", o); self.assertIn("10.00", o)

unittest.main(argv=["hidden"], verbosity=0)
