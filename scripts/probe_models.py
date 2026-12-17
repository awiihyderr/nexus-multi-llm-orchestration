"""Reconcile the local model catalog against OpenRouter's live ``/models`` list.

This performs **no inference**: it is a single authenticated ``GET``, so it costs
nothing. What it checks is whether the hand-maintained price card in
:mod:`nexus.gateway.catalog` still matches reality:

* every catalog slug still exists upstream;
* the prompt/completion prices still match (drift is reported, not silently
  accepted, because cost estimation must stay truthful);
* which free models are currently available.

Run it before any live work::

    MOCK_LLM=false python scripts/probe_models.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nexus.config import get_settings
from nexus.gateway import catalog
from nexus.gateway.openrouter import OpenRouterClient
from nexus.observability import configure_logging

PRICE_TOLERANCE = 1e-9


def _price(entry: dict[str, Any], key: str) -> float:
    """OpenRouter reports USD per token; the catalog stores USD per 1M tokens."""
    raw = (entry.get("pricing") or {}).get(key)
    try:
        return float(raw) * 1_000_000 if raw is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Probe the OpenRouter model catalog")
    parser.add_argument("--json", action="store_true", help="emit the full JSON report")
    parser.add_argument(
        "--list-free", action="store_true", help="list every free model upstream"
    )
    args = parser.parse_args(argv)

    configure_logging()
    settings = get_settings()
    if not settings.openrouter_api_key:
        print("OPENROUTER_API_KEY is not set.", file=sys.stderr)
        return 2

    client = OpenRouterClient(
        api_key=settings.openrouter_api_key,
        base_url=settings.openrouter_base_url,
        app_title=settings.openrouter_app_title,
        referer=settings.openrouter_referer,
        timeout_s=settings.request_timeout_s,
    )
    try:
        upstream = client.list_models()
    finally:
        client.close()

    by_id = {entry.get("id"): entry for entry in upstream}
    rows: list[dict[str, Any]] = []
    missing: list[str] = []
    drifted: list[dict[str, Any]] = []

    for spec in catalog.ALL_MODELS:
        entry = by_id.get(spec.model_id)
        if entry is None:
            missing.append(spec.model_id)
            rows.append({"model_id": spec.model_id, "available": False})
            continue

        live_prompt = _price(entry, "prompt")
        live_completion = _price(entry, "completion")
        prompt_drift = abs(live_prompt - spec.prompt_usd_per_mtok) > PRICE_TOLERANCE
        completion_drift = (
            abs(live_completion - spec.completion_usd_per_mtok) > PRICE_TOLERANCE
        )
        row = {
            "model_id": spec.model_id,
            "available": True,
            "catalog_prompt_usd_per_mtok": spec.prompt_usd_per_mtok,
            "live_prompt_usd_per_mtok": round(live_prompt, 6),
            "catalog_completion_usd_per_mtok": spec.completion_usd_per_mtok,
            "live_completion_usd_per_mtok": round(live_completion, 6),
            "live_context_window": entry.get("context_length"),
            "catalog_context_window": spec.context_window,
            "price_drift": prompt_drift or completion_drift,
        }
        rows.append(row)
        if prompt_drift or completion_drift:
            drifted.append(row)

    free_upstream = sorted(
        entry["id"]
        for entry in upstream
        if entry.get("id")
        and _price(entry, "prompt") == 0.0
        and _price(entry, "completion") == 0.0
    )

    report = {
        "upstream_model_count": len(upstream),
        "catalog_model_count": len(catalog.ALL_MODELS),
        "missing_from_upstream": missing,
        "price_drift_count": len(drifted),
        "price_drift": drifted,
        "free_models_upstream": len(free_upstream),
        "catalog": rows,
    }
    if args.list_free:
        report["free_model_ids_upstream"] = free_upstream

    if args.json:
        print(json.dumps(report, indent=2))
        return 0 if not missing else 1

    print(f"OpenRouter advertises {len(upstream)} models; "
          f"{len(free_upstream)} are zero-cost.")
    print(f"Local catalog: {len(catalog.ALL_MODELS)} models\n")
    print(f"{'model':46s} {'up':4s} {'prompt $/Mtok':>22s} {'completion $/Mtok':>22s}")
    print("-" * 98)
    for row in rows:
        if not row["available"]:
            print(f"{row['model_id']:46s} {'NO':4s} {'-':>22s} {'-':>22s}")
            continue
        prompt = (
            f"{row['catalog_prompt_usd_per_mtok']} / {row['live_prompt_usd_per_mtok']}"
        )
        completion = (
            f"{row['catalog_completion_usd_per_mtok']} / "
            f"{row['live_completion_usd_per_mtok']}"
        )
        flag = "!!" if row["price_drift"] else "ok"
        print(f"{row['model_id']:46s} {flag:4s} {prompt:>22s} {completion:>22s}")

    print("\n(catalog / live values shown side by side)")
    if missing:
        print(f"\nMISSING UPSTREAM: {missing}")
    if drifted:
        print(f"\nPRICE DRIFT on {len(drifted)} model(s) - update the catalog.")
    if not missing and not drifted:
        print("\nCatalog is in sync with upstream pricing.")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
