# One-off migration: "gpt-5.4-2" and "gpt-5.4" are the SAME underlying
# model under two separately-provisioned Azure deployment names, not two
# different models (see judge_steering.py's JUDGE_DEPLOYMENT docstring).
# Historical *_judged.json files recorded whichever deployment name
# actually answered the call, so some say "gpt-5.4-2" and some say
# "gpt-5.4" even though they're directly comparable -- this rewrites every
# "gpt-5.4-2" occurrence in the "deployment"/"deployments" metadata field
# to "gpt-5.4" so the recorded name is consistent across the whole repo.
#
# Does NOT touch "gpt-4o" entries inside a "deployments" list (those ARE a
# genuinely different model, e.g. the known 180-file gpt-4o/gpt-5.4-2 mix
# from before judge_steering.py was fixed to call only one deployment --
# renaming the gpt-5.4-2 entry there doesn't make that file single-judge,
# it just normalizes the name of the one deployment that happens to
# already be gpt-5.4-family).
#
# Also rewrites every per-verdict "_judge_deployment" field nested inside
# "prompts"[*]["results"][*]["judge"] (added by a later judge_steering.py
# revision to record exactly which deployment answered that one call) --
# same rename, same reasoning, just a different (nested) location in the
# same file.
#
# Usage:
#   python scripts/rename_gpt54_deployment.py --dry-run   # preview, no writes
#   python scripts/rename_gpt54_deployment.py             # actually rewrite

import argparse
import glob
import json
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
OLD_NAME = "gpt-5.4-2"
NEW_NAME = "gpt-5.4"


def _rewrite_metadata_fields(data: dict) -> bool:
    """Rewrites the top-level "deployment"/"deployments" fields in place.
    Returns True iff anything changed."""
    changed = False
    if data.get("deployment") == OLD_NAME:
        data["deployment"] = NEW_NAME
        changed = True
    if isinstance(data.get("deployments"), list):
        new_list = [NEW_NAME if d == OLD_NAME else d for d in data["deployments"]]
        if new_list != data["deployments"]:
            data["deployments"] = new_list
            changed = True
    return changed


def _rewrite_nested_judge_deployment(data: dict) -> bool:
    """Rewrites every prompts[*].results[*].judge._judge_deployment field
    in place. Returns True iff anything changed. Tolerant of files that
    predate this field (missing "prompts"/"results"/"judge" keys are
    simply skipped, not an error)."""
    changed = False
    for entry in data.get("prompts", []):
        for result in entry.get("results", []):
            judge = result.get("judge")
            if isinstance(judge, dict) and judge.get("_judge_deployment") == OLD_NAME:
                judge["_judge_deployment"] = NEW_NAME
                changed = True
    return changed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="preview changes without writing")
    args = parser.parse_args()

    pattern = os.path.join(REPO_ROOT, "results", "**", "*_judged.json")
    paths = sorted(glob.glob(pattern, recursive=True))
    print(f"scanning {len(paths)} *_judged.json files under results/...")

    n_changed = 0
    for path in paths:
        try:
            with open(path) as f:
                data = json.load(f)
        except (json.JSONDecodeError, OSError) as e:
            print(f"  SKIP (unreadable): {path} ({e})")
            continue

        # Detect-only pass shares the exact same logic migrate_file uses to
        # write, applied to an in-memory copy -- so --dry-run can never
        # drift out of sync with what an actual run would change.
        would_change = _rewrite_metadata_fields(data) or _rewrite_nested_judge_deployment(data)
        if not would_change:
            continue

        rel = os.path.relpath(path, REPO_ROOT)
        if args.dry_run:
            print(f"  would rewrite: {rel}")
        else:
            with open(path, "w") as f:
                json.dump(data, f, indent=2)
            print(f"  rewrote: {rel}")
        n_changed += 1

    verb = "would be" if args.dry_run else "were"
    print(f"{n_changed}/{len(paths)} files {verb} changed ({OLD_NAME!r} -> {NEW_NAME!r}).")


if __name__ == "__main__":
    main()
