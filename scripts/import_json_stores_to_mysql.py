from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.core.config import settings
from backend.app.stores.migration import build_mysql_import_plan, import_json_stores


def main() -> int:
    parser = argparse.ArgumentParser(description="Import core JSON stores into an existing MySQL schema")
    parser.add_argument("--database-url", default=settings.database_url)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--allow-dangling-references", action="store_true")
    args = parser.parse_args()
    plan = build_mysql_import_plan()
    print(f"planned_rows={plan.row_count} warnings={len(plan.warnings)}")
    for warning in plan.warnings:
        print(f"WARNING {warning}")
    if not args.dry_run:
        import_json_stores(args.database_url, strict=not args.allow_dangling_references)
        print("import completed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
