"""Run SQL on the same database the app uses (DATABASE_URL from config.py).
  python query_db.py                              interactive
  python query_db.py "select * from products"     one query
  python query_db.py --write "update products set stock=5 where sku='TEA-RED-250'"
  python query_db.py --limit 200 "select * from vendor_products"
Dot commands (interactive or one-shot):  .tables   .schema   .schema products   .quit
Default is READ-ONLY: every query is rolled back. Use --write to save changes.
Works on postgres and sqlite."""
import argparse
import asyncio

from sqlalchemy import inspect, text

import config
from models import DB_URL, engine, mask_url

CELL_MAX = 40


def show(cols, rows, limit):
    shown = rows[:limit]
    cells = [[("NULL" if v is None else str(v))[:CELL_MAX] for v in r] for r in shown]
    widths = [max([len(c)] + [len(r[i]) for r in cells]) for i, c in enumerate(cols)]
    line = "-+-".join("-" * w for w in widths)
    print(" | ".join(c.ljust(w) for c, w in zip(cols, widths)))
    print(line)
    for r in cells:
        print(" | ".join(v.ljust(w) for v, w in zip(r, widths)))
    extra = f" (showing {limit}, use --limit)" if len(rows) > limit else ""
    print(f"{len(rows)} row(s){extra}")


async def dot_command(cmd):
    parts = cmd.split()
    async with engine.connect() as conn:
        if parts[0] == ".tables":
            names = await conn.run_sync(lambda c: inspect(c).get_table_names())
            for n in sorted(names):
                cnt = (await conn.execute(text(f'select count(*) from "{n}"'))).scalar()
                print(f"{n:22} {cnt} rows")
        elif parts[0] == ".schema":
            def get(c):
                i = inspect(c)
                return {t: i.get_columns(t) for t in (parts[1:] or i.get_table_names())}
            for t, cols in (await conn.run_sync(get)).items():
                print(f"\n{t}")
                for col in cols:
                    print(f"  {col['name']:14} {str(col['type']):14} {'NOT NULL' if not col['nullable'] else ''}")
        else:
            print("unknown. try .tables  .schema [table]  .quit")


async def run_sql(sql, write, limit):
    async with engine.connect() as conn:
        try:
            res = await conn.execute(text(sql))
            if res.returns_rows:
                show(list(res.keys()), res.fetchall(), limit)
            else:
                print(f"{res.rowcount} row(s) affected")
            if write:
                await conn.commit()
                print("saved")
            else:
                await conn.rollback()
                if not res.returns_rows:
                    print("READ-ONLY mode: rolled back, nothing saved. Use --write to save.")
        except Exception as e:
            await conn.rollback()
            print(f"ERROR: {type(e).__name__}: {str(e)[:300]}")


async def handle(line, write, limit):
    line = line.strip().rstrip(";")
    if not line:
        return True
    if line in {".quit", ".exit", "quit", "exit"}:
        return False
    if line.startswith("."):
        await dot_command(line)
    else:
        await run_sql(line, write, limit)
    return True


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sql", nargs="?")
    ap.add_argument("--write", action="store_true", help="save changes (default: read-only)")
    ap.add_argument("--limit", type=int, default=50)
    a = ap.parse_args()
    print(f"db: {mask_url(DB_URL)}  [{'WRITE' if a.write else 'read-only'}]")
    try:
        if a.sql:
            await handle(a.sql, a.write, a.limit)
        else:
            print("type SQL or .tables / .schema / .quit")
            while True:
                try:
                    line = await asyncio.to_thread(input, "sql> ")
                except (EOFError, KeyboardInterrupt):
                    break
                if not await handle(line, a.write, a.limit):
                    break
    finally:
        await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
