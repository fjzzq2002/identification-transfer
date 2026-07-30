#!/usr/bin/env python3
"""Swap one model x teacher cell in place inside an existing Docent collection.

Re-running a training cell changes its transcripts but not the collection it
belongs to. Re-uploading the whole collection would mint a new id and break
links already published, so this deletes just that cell's agent runs and adds
the rebuilt ones, leaving the collection id — and every other cell — untouched.

Usage:
  python replace_docent_cell.py --student Qwen3.5-4B --teacher deepseek-v3 \
      --collection <id> --which identity
  ... --dry-run    # report what would be deleted and added, change nothing
"""

from __future__ import annotations

import argparse

from docent import Docent

from ingest_docent import (COLLECTIONS, load_api_key)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--collection", required=True, help="existing collection id")
    ap.add_argument("--which", required=True, choices=["identity", "extended"],
                    help="which builder produces this collection's runs")
    ap.add_argument("--student", required=True, help="metadata.student, e.g. Qwen3.5-4B")
    ap.add_argument("--teacher", required=True, help="metadata.teacher, e.g. deepseek-v3")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    client = Docent(api_key=load_api_key())
    client.auto_flush = False

    # 1. which runs in the collection belong to this cell?
    sql = f"""
    SELECT agent_runs.id AS id FROM agent_runs
    WHERE agent_runs.metadata_json->>'student' = '{args.student}'
      AND agent_runs.metadata_json->>'teacher' = '{args.teacher}'
    """
    stale = [r["id"] for r in client.dql_result_to_dicts(client.execute_dql(args.collection, sql))]

    # 2. rebuild that cell from what is now on disk
    runs, _notes = COLLECTIONS[args.which]["build"]()
    fresh = [r for r in runs
             if r.metadata.get("student") == args.student
             and r.metadata.get("teacher") == args.teacher]

    print(f"collection {args.collection}")
    print(f"  cell {args.student} x {args.teacher}: {len(stale)} runs on the server, "
          f"{len(fresh)} rebuilt from disk")
    if not fresh:
        raise SystemExit("nothing rebuilt for that cell — check --student/--teacher spelling")
    if len(stale) != len(fresh):
        print("  NOTE: counts differ; the cell's probe set or sample count changed")
    if args.dry_run:
        return

    if stale:
        n = client.delete_agent_runs(args.collection, stale)
        print(f"  deleted {n}")
    client.add_agent_runs(args.collection, fresh)
    print(f"  added {len(fresh)}")

    total = client.dql_result_to_dicts(
        client.execute_dql(args.collection, "SELECT COUNT(*) AS n FROM agent_runs"))
    check = client.dql_result_to_dicts(client.execute_dql(args.collection, sql))
    print(f"  cell now holds {len(check)} runs; collection total reported as {total}")


if __name__ == "__main__":
    main()
