"""Build sample shop database. Run: python seed_db.py   (add --reset --yes to wipe and rebuild)
Uses DATABASE_URL from config. Prices and stock are sample data."""
import asyncio
import sys
from datetime import datetime, timedelta, timezone

from sqlalchemy import func, select, text

import models
from logger import get_logger
from models import Order, OrderItem, Product, Session, Vendor, VendorProduct

# sku, name, brand, size, price(INR), stock, reorder_qty
log = get_logger(__name__)

PRODUCTS = [
    ("DOSA-MTR-500", "dosa batter", "MTR", "500g", 85, 1, 10),   # only 1 left: partial-stock case
    ("DOSA-IDS-1KG", "dosa batter", "iD", "1kg", 120, 12, 10),
    ("DOSA-NAN-500", "dosa batter", "Nandini", "500g", 70, 0, 10),  # out of stock case
    ("IDLI-IDS-1KG", "idli batter", "iD", "1kg", 115, 8, 10),
    ("MILK-NAN-500", "milk", "Nandini", "500ml", 27, 40, 30),
    ("MILK-NAN-1L", "milk", "Nandini", "1l", 54, 25, 20),
    ("CURD-NAN-500", "curd", "Nandini", "500g", 35, 15, 10),
    ("BREAD-BRT-400", "bread", "Britannia", "400g", 45, 10, 10),
    ("EGG-LOC-12", "eggs", "Local", "12pcs", 84, 20, 10),
    ("PANEER-AMU-200", "paneer", "Amul", "200g", 95, 6, 10),
    ("BUTTER-AMU-100", "butter", "Amul", "100g", 58, 9, 10),
    ("GHEE-NAN-500", "ghee", "Nandini", "500ml", 310, 4, 5),
    ("ATTA-ASH-5KG", "atta", "Aashirvaad", "5kg", 290, 7, 5),
    ("RICE-SON-5KG", "rice", "Sonamasuri", "5kg", 340, 5, 5),
    ("DAL-TUR-1KG", "toor dal", "Tata Sampann", "1kg", 180, 11, 10),
    ("SUGAR-LOC-1KG", "sugar", "Local", "1kg", 48, 30, 20),
    ("SALT-TAT-1KG", "salt", "Tata", "1kg", 28, 22, 10),
    ("TEA-RED-250", "tea", "Red Label", "250g", 140, 0, 10),       # out of stock case
    ("COFFEE-BRU-200", "coffee", "Bru", "200g", 365, 3, 5),
    ("TOMATO-LOC-1KG", "tomato", "Local", "1kg", 40, 18, 15),
    ("ONION-LOC-1KG", "onion", "Local", "1kg", 45, 25, 20),
    ("POTATO-LOC-1KG", "potato", "Local", "1kg", 38, 20, 20),
]

# vendor_id, name, cost as share of shop price
VENDORS = [
    ("V1", "Sri Ganesh Traders", 0.78),
    ("V2", "Metro Wholesale", 0.74),         # usually cheapest
    ("V3", "Fresh Basket Distributors", 0.80),
]
V2_OUT_OF_STOCK = {"DOSA-MTR-500", "GHEE-NAN-500"}  # cheapest vendor has none: tests fallback


def _ago(hours: int) -> datetime:
    return datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(hours=hours)


async def seed(reset: bool = False) -> bool:
    async with models.engine.begin() as conn:
        if reset:
            await conn.run_sync(models.Base.metadata.drop_all)
        await conn.run_sync(models.Base.metadata.create_all)
    async with Session() as s:
        if not models.IS_SQLITE:                     # two workers seeding at once: second waits, then sees data
            await s.execute(text("select pg_advisory_xact_lock(727202)"))
        if (await s.execute(select(func.count()).select_from(Product))).scalar():
            return False  # already seeded
        for sku, name, brand, size, price, stock, rq in PRODUCTS:
            s.add(Product(sku=sku, name=name, brand=brand, size=size, price=price, stock=stock, reorder_qty=rq))
        for vid, vname, _ in VENDORS:
            s.add(Vendor(vendor_id=vid, name=vname))
        await s.flush()
        for sku, _n, _b, _sz, price, _st, rq in PRODUCTS:
            for vid, _vn, share in VENDORS:
                out = vid == "V2" and sku in V2_OUT_OF_STOCK
                s.add(VendorProduct(vendor_id=vid, sku=sku, unit_cost=round(price * share, 2),
                                    stock=0 if out else rq * 5))
        # two past paid orders (for post-delivery / refund tests later)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        o1 = Order(customer_id="cust_001", total=209, method="upi", status="paid", payment_ref="UPI-0001",
                   delivered_at=now - timedelta(hours=2))        # inside claim window
        o2 = Order(customer_id="cust_002", total=338, method="card", status="paid", payment_ref="CARD-0001",
                   delivered_at=now - timedelta(hours=72))       # outside claim window
        s.add_all([o1, o2])
        await s.flush()
        s.add_all([
            OrderItem(order_id=o1.order_id, sku="MILK-NAN-500", qty=2, unit_price=27),
            OrderItem(order_id=o1.order_id, sku="DOSA-IDS-1KG", qty=1, unit_price=120),
            OrderItem(order_id=o1.order_id, sku="CURD-NAN-500", qty=1, unit_price=35),
            OrderItem(order_id=o2.order_id, sku="PANEER-AMU-200", qty=2, unit_price=95),
            OrderItem(order_id=o2.order_id, sku="BUTTER-AMU-100", qty=1, unit_price=58),
            OrderItem(order_id=o2.order_id, sku="ONION-LOC-1KG", qty=2, unit_price=45),
        ])
        await s.commit()
    log.info("demo data seeded: %d products, %d vendors", len(PRODUCTS), len(VENDORS))
    return True


async def _main():
    reset = "--reset" in sys.argv
    print(f"database: {models.mask_url(models.DB_URL)}")
    if reset and "--yes" not in sys.argv:
        if input("--reset DELETES every table and all its data. Type yes to continue: ").strip().lower() != "yes":
            print("cancelled")
            return
    done = await seed(reset=reset)
    print("seeded" if done else "already has data (use --reset to rebuild)")
    await models.engine.dispose()


if __name__ == "__main__":
    asyncio.run(_main())