# Copyright (c) 2026 Red Hat, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Backfill ``dossier_human.md`` from an existing ``dossier.md``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from auto_bug_fix.dossier import format_dossier_human, parse_dossier_markdown


def _tracker_info(path: Path) -> tuple[str, dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("tracker JSON is not an object")
    outcome = data.get("outcome", "")
    if not isinstance(outcome, str):
        raise ValueError("tracker JSON 'outcome' is not a string")
    phases = data.get("phases") or []
    if not isinstance(phases, list):
        raise ValueError("tracker JSON 'phases' is not a list")
    gates: dict[str, str] = {}
    for index, phase in enumerate(phases):
        if not isinstance(phase, dict):
            raise ValueError(f"tracker JSON phases[{index}] is not an object")
        decisions = phase.get("gate_decisions") or {}
        if not isinstance(decisions, dict):
            raise ValueError(
                f"tracker JSON phases[{index}].gate_decisions is not an object"
            )
        gates.update(decisions)
    return outcome, gates


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Render a deterministic dossier_human.md review view from an "
            "existing dossier.md. No LLM is involved."
        )
    )
    parser.add_argument("dossier", type=Path)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Output path (default: dossier_human.md beside the dossier).",
    )
    parser.add_argument(
        "--tracker",
        type=Path,
        help="Optional tracker JSON; supplies outcome and gate values.",
    )
    args = parser.parse_args(argv)

    dossier = parse_dossier_markdown(args.dossier.read_text(encoding="utf-8"))
    outcome = ""
    gates: dict[str, str] = {}
    tracker = args.tracker
    if tracker is None and dossier.issue_id:
        candidates = sorted(args.dossier.parent.glob(f"{dossier.issue_id}_*.json"))
        if candidates:
            tracker = candidates[-1]
    if tracker is not None and tracker.exists():
        try:
            outcome, gates = _tracker_info(tracker)
        except (OSError, json.JSONDecodeError, ValueError) as e:
            print(
                f"Could not read tracker JSON at {tracker}: {e}; "
                "outcome and gates are not recorded.",
                file=sys.stderr,
            )
    else:
        where = f" at {tracker}" if tracker is not None else ""
        print(
            f"No tracker JSON found{where}; outcome and gates are not recorded.",
            file=sys.stderr,
        )

    output = args.output or args.dossier.with_name("dossier_human.md")
    output.write_text(
        format_dossier_human(
            dossier,
            outcome=outcome,
            gates=gates,
            dossier_name=args.dossier.name,
        ),
        encoding="utf-8",
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
