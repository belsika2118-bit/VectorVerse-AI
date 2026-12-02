"""Builds the Markdown report. Pure function: easy to test."""

from typing import Any

from app.services.history_core import flatten, numeric_metrics

MAX_ROWS = 60

CAVEATS = {
    "evaluation": "Retrieval quality on your own test set. Small sets are noisy: check the confidence intervals, and do not report scores on questions you tuned on.",
    "benchmark": "Synthetic clustered vectors on one machine. Latency is single-query wall-clock time. Compare setups, do not predict results on real documents.",
    "advanced_search": "A single search is an anecdote, not a measurement. Use the Evaluation Lab for comparisons.",
    "rag": "A valid citation shows what the model claims it used, not that the sentence is true. Check the sources.",
}
DEFAULT_CAVEAT = "Runs may differ in data, model or machine load. Check the parameters before comparing."


def cell(value: Any) -> str:
    text = "–" if value is None else str(value)
    return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _table(headers: list[str], rows: list[list[Any]]) -> list[str]:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(cell(c) for c in row) + " |" for row in rows]
    return lines


def _kv(title: str, data: Any) -> list[str]:
    flat = flatten(data)
    if not flat:
        return [f"**{title}:** not recorded", ""]
    items = list(flat.items())
    lines = [f"**{title}**", ""] + _table(["Key", "Value"], [[k, v] for k, v in items[:MAX_ROWS]])
    if len(items) > MAX_ROWS:
        lines.append(f"\n_{len(items) - MAX_ROWS} more entries not shown._")
    return lines + [""]


def build_report(
    title: str, notes: str, runs: list[dict[str, Any]], environment: dict[str, Any], generated_at: str
) -> str:
    runs = sorted(runs, key=lambda r: r["id"])
    heading = " ".join(title.split()) or "VectorVerse report"
    out = [f"# {heading}", "", f"Generated: {generated_at}", f"Runs included: {len(runs)}", ""]

    if notes.strip():
        out += ["## Notes", "", notes.strip(), ""]

    if environment:
        out += ["## Machine", ""]
        out += [f"- {k}: {v}" for k, v in environment.items()] + [""]

    modules = list(dict.fromkeys(r["module"] for r in runs))
    out += ["## Caveats", ""]
    out += [f"- **{m}:** {CAVEATS.get(m, DEFAULT_CAVEAT)}" for m in modules] + [""]

    for module in modules:
        group = [r for r in runs if r["module"] == module]
        if len(group) < 2:
            continue
        names = sorted({k for r in group for k in r["metrics"]})
        if not names:
            continue
        out += [f"## Comparison: {module}", ""]
        rows = [[n] + [r["metrics"].get(n) for r in group] for n in names[:MAX_ROWS]]
        out += _table(["Metric"] + [f"#{r['id']}" for r in group], rows) + [""]

    out += ["## Runs", ""]
    for r in runs:
        duration = "not recorded" if r.get("duration_ms") is None else f"{round(float(r['duration_ms']))} ms"
        out += [f"### Run #{r['id']}: {cell(r['name'])}", "",
                f"- Module: {r['module']}", f"- When: {r.get('created_at') or 'not recorded'}",
                f"- Duration: {duration}", ""]
        out += _kv("Parameters", r.get("parameters"))
        out += _kv("Results", r.get("result"))
    return "\n".join(out).rstrip() + "\n"