import json
import os
import sys

from src.replay import ReplayStream, SETUP_NAMES, replay_files_exist

OUT_JSON = os.path.join("data", "final_results.json")
OUT_MD = os.path.join("data", "final_results.md")


def format_markdown_table(results: dict[str, dict]) -> str:
    lines = [
        "# NeuroRoute Final Evaluation Results",
        "",
        "> Note: Prices are simulated (`$0.05` / `$0.30` / `$1.50` per 1M tokens); latency and tokens are measured.",
        "",
        "| Setup | Queries | Cost / 1k ($) | % Saved vs Strong | Relative Acc (%) | Latency p50 (s) | Latency p95 (s) | SLA Violation Rate | Net Savings ($) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in SETUP_NAMES:
        row = results[name]
        lines.append(
            f"| {name} | {row['queries']} | ${row['cost_per_1000']:.4f} | "
            f"{row['pct_saved_vs_always_strong']:.2f}% | {row['relative_accuracy_pct']:.2f}% | "
            f"{row['latency_p50']:.3f} | {row['latency_p95']:.3f} | "
            f"{row['sla_violation_rate']:.4f} | ${row['net_savings_usd']:.6f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    if not replay_files_exist():
        print(
            "Evaluation data not found (need data/test.csv, data/results_test.csv, and data/router.pkl).\n"
            "Run data collection and router training first:\n"
            "  python src/build_dataset.py\n"
            "  python src/run_all_tiers.py --split train\n"
            "  python src/run_all_tiers.py --split test\n"
            "  python -m src.train_router"
        )
        return 0

    stream = ReplayStream()
    for _ in range(stream.total_questions):
        stream.step()

    results = stream.detailed_evaluation()
    summary = stream.metrics()

    payload = {
        "data_mode": summary["data_mode"],
        "prices_note": summary.get("prices_note", ""),
        "sla": summary["sla"],
        "final_tau": summary["tau"],
        "audited": summary["audited"],
        "audit_overhead_cost_usd": summary["audit_overhead_cost"],
        "net_savings_usd": summary["net_savings"],
        "setups": results,
    }

    os.makedirs("data", exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    md = format_markdown_table(results)
    with open(OUT_MD, "w", encoding="utf-8") as f:
        f.write(md)

    print(md)
    print(f"Saved {OUT_JSON} and {OUT_MD}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
