def money(cents):
    return f"{cents // 100}.{cents % 100:02d}"


def monthly(entries):
    """{month: {category: cents}}, months in order."""
    out = {}
    for e in entries:
        out.setdefault(e.month, {}).setdefault(e.category, 0)
        out[e.month][e.category] += e.cents
    return dict(sorted(out.items()))


def render(report):
    lines = []
    for month, cats in report.items():
        lines.append(month)
        for name, cents in sorted(cats.items()):
            lines.append(f"  {name:<12}{money(cents):>10}")
        lines.append(f"  {'total':<12}{money(sum(cats.values())):>10}")
    return "\n".join(lines)
