#!/usr/bin/env python3
"""One-screen status of the self-scheduling YouTube collector.

Shows, from the collector's own bookkeeping in S3 and CloudWatch:

* whether a run is in progress right now (its lease) and how long it has left
* today's YouTube quota (units used / left; Pacific-time day)
* the last run's decision: did it schedule a follow-up, when, or why it stopped
* pending one-time follow-up schedules (``yt-continue-*``)
* the discovery registry: videos collected, by publish year vs the per-year cap,
  and comments by comment year
* new post files written today, and the latest log lines that matter

Uses the AWS CLI (``aws``), so it works with ``aws login`` / SSO sessions.

Usage
-----
    python scripts/collector_status.py                 # one snapshot
    python scripts/collector_status.py --watch 30      # refresh every 30 s
    python scripts/collector_status.py --logs 60       # more log lines (default 25)
    python scripts/collector_status.py --follow        # live-tail the Lambda logs

To tail the raw logs yourself:
    aws logs tail /aws/lambda/<function> --region us-east-2 --follow --since 15m
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time

REGION = "us-east-2"
FUNCTION = "AiSentimentScraperStack-CollectorLambda959B3B7F-tE7UjjlfpwEz"
BUCKET = "aisentimentscraperstack-outputbucket7114eb27-5xtr0eqeehlc"
DAILY_UNITS = 10_000
YEAR_CAP = 1500
UTC = dt.timezone.utc


def aws(*args: str, timeout: int = 60) -> tuple[int, str]:
    try:
        res = subprocess.run(["aws", *args, "--region", REGION], capture_output=True,
                             text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, str(exc)
    return res.returncode, (res.stdout if res.returncode == 0 else res.stderr)


def s3_json(key: str):
    code, out = aws("s3", "cp", f"s3://{BUCKET}/{key}", "-")
    if code != 0:
        return None
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        return None


def fmt_dur(seconds: float) -> str:
    seconds = int(max(0, seconds))
    return f"{seconds // 60}m{seconds % 60:02d}s"


def section(title: str) -> None:
    print(f"\n== {title} " + "=" * max(0, 60 - len(title)))


def snapshot(log_lines: int) -> None:
    now = dt.datetime.now(UTC)
    pt_date = (now - dt.timedelta(hours=8)).strftime("%Y-%m-%d")
    print(f"Collector status  |  {now:%Y-%m-%d %H:%M:%S} UTC  |  PT day {pt_date}")

    # --- run state ---------------------------------------------------------
    sched = s3_json("_manifest/youtube_schedule.json")
    section("Run state")
    if sched is None:
        print("no schedule state yet (no run has completed or started)")
    else:
        until = float(sched.get("running_until") or 0)
        if until > now.timestamp():
            print(f"RUNNING  - lease ends in {fmt_dur(until - now.timestamp())} "
                  f"(run stops itself ~2.5 min earlier)")
        else:
            print("idle (no run in progress)")
        print(f"runs today (PT {sched.get('date_pt')}): {sched.get('runs', 0)}   "
              f"idle runs in a row: {sched.get('idle', 0)}")
        d = sched.get("last_decision")
        if d:
            nxt = f" -> next run at {d['run_at'][:19]}Z" if d.get("scheduled") else ""
            print(f"last decision: follow-up scheduled={d.get('scheduled')} "
                  f"({d.get('reason')}){nxt}")
            print(f"  new videos {d.get('new_videos')}, cut off by time {d.get('time_cutoff')}, "
                  f"units left {d.get('remaining_units')}  [decided {str(d.get('at'))[:19]}Z]")

    # --- quota -------------------------------------------------------------
    section("YouTube quota")
    q = s3_json("_manifest/youtube_quota.json")
    if q is None:
        print("no quota file yet")
    elif q.get("date_pt") != pt_date:
        print(f"quota file is from PT {q.get('date_pt')} (a new day: {DAILY_UNITS:,} units available)")
    else:
        used = int(q.get("consumed", 0))
        bar = "#" * int(30 * used / DAILY_UNITS) + "-" * (30 - int(30 * used / DAILY_UNITS))
        print(f"[{bar}] {used:,} / {DAILY_UNITS:,} used, {DAILY_UNITS - used:,} left")

    # --- pending follow-ups --------------------------------------------------
    section("Pending follow-up schedules")
    code, out = aws("scheduler", "list-schedules", "--name-prefix", "yt-continue",
                    "--query", "Schedules[].Name", "--output", "json")
    names = json.loads(out) if code == 0 and out.strip() else []
    if not names:
        print("none")
    for name in names[:5]:
        c2, o2 = aws("scheduler", "get-schedule", "--name", name,
                     "--query", "ScheduleExpression", "--output", "text")
        print(f"{name}  {o2.strip() if c2 == 0 else '?'}")

    # --- registry / balance ----------------------------------------------------
    section("Discovery registry")
    seen = s3_json("_manifest/youtube_seen.json")
    state = s3_json("_manifest/youtube_search_state.json")
    if seen:
        print(f"videos collected (registry): {seen.get('count', len(seen.get('ids', []))):,}")
    if state:
        print(f"searches logged: {len(state.get('searches', {})):,}   "
              f"queries tried: {len(state.get('queries', {})):,}")
        years = state.get("years", {})
        if years:
            print(f"videos by publish year (cap {YEAR_CAP:,}):")
            for y in sorted(years):
                n = years[y]
                print(f"  {y}: {n:>5,} {'#' * int(24 * min(n, YEAR_CAP) / YEAR_CAP)}"
                      f"{'  FULL' if n >= YEAR_CAP else ''}")
        cy = state.get("comment_years", {})
        if cy:
            print("comments by comment year: " + ", ".join(f"{y}:{cy[y]:,}" for y in sorted(cy)))

    # --- output files ----------------------------------------------------------
    section("New post files today (UTC)")
    code, out = aws("s3", "ls", f"s3://{BUCKET}/youtube/{now:%Y-%m-%d}/posts/")
    rows = [l for l in out.splitlines() if l.strip()] if code == 0 else []
    print(f"{len(rows)} file(s)" + (f"; latest: {rows[-1].strip()}" if rows else ""))

    # --- logs ----------------------------------------------------------------------
    section(f"Recent log lines (DIAG / errors, last {log_lines})")
    code, out = aws("logs", "tail", f"/aws/lambda/{FUNCTION}", "--since", "3h",
                    "--filter-pattern", '?DIAG ?ERROR ?Traceback ?"timed out"',
                    "--format", "short", timeout=90)
    if code != 0:
        print("could not read logs (no log group yet, or no permission)")
    else:
        lines = [l for l in out.splitlines() if l.strip()]
        for l in lines[-log_lines:]:
            print(l[:230])
        if not lines:
            print("(no matching lines in the last 3 hours)")


def follow() -> int:
    cmd = ["aws", "logs", "tail", f"/aws/lambda/{FUNCTION}", "--region", REGION,
           "--follow", "--since", "15m", "--format", "short"]
    print("Live log tail (Ctrl+C to stop):", " ".join(cmd), "\n")
    try:
        return subprocess.call(cmd)
    except KeyboardInterrupt:
        return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--watch", type=int, default=0, metavar="SECONDS",
                   help="Refresh the snapshot every SECONDS seconds.")
    p.add_argument("--logs", type=int, default=25, help="Log lines to show (default 25).")
    p.add_argument("--follow", action="store_true", help="Live-tail the raw Lambda logs.")
    args = p.parse_args(argv)

    if args.follow:
        return follow()
    try:
        while True:
            if args.watch:
                os.system("cls" if os.name == "nt" else "clear")
            snapshot(args.logs)
            if not args.watch:
                return 0
            print(f"\n(refreshing every {args.watch}s; Ctrl+C to stop)")
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
