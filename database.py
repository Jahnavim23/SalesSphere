"""SQLite database management and SQL analytics queries for SalesSphere."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pandas as pd


DEFAULT_DB_PATH = Path(os.getenv("DB_PATH", "data/salessphere.db"))


class DatabaseManager:
    """Manages SQLite schema, indexed batch inserts, duplicate prevention, and SQL analytics."""

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Yield a configured SQLite connection with foreign keys enabled."""
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize_schema(self) -> None:
        """Create normalized tables and required performance indexes."""
        schema_sql = """
        CREATE TABLE IF NOT EXISTS Products (
            stock_code TEXT PRIMARY KEY,
            description TEXT NOT NULL,
            unit_price REAL NOT NULL CHECK (unit_price > 0)
        );

        CREATE TABLE IF NOT EXISTS Customers (
            customer_id TEXT PRIMARY KEY,
            country TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS Transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            invoice_no TEXT NOT NULL,
            stock_code TEXT NOT NULL,
            customer_id TEXT NOT NULL,
            quantity INTEGER NOT NULL CHECK (quantity > 0),
            unit_price REAL NOT NULL CHECK (unit_price > 0),
            total_revenue REAL NOT NULL CHECK (total_revenue >= 0),
            invoice_date TEXT NOT NULL,
            country TEXT NOT NULL,
            UNIQUE (invoice_no, stock_code, customer_id, invoice_date, quantity, unit_price),
            FOREIGN KEY (stock_code) REFERENCES Products(stock_code),
            FOREIGN KEY (customer_id) REFERENCES Customers(customer_id)
        );

        CREATE INDEX IF NOT EXISTS idx_transactions_invoice_date ON Transactions(invoice_date);
        CREATE INDEX IF NOT EXISTS idx_transactions_stock_code ON Transactions(stock_code);
        CREATE INDEX IF NOT EXISTS idx_transactions_customer_id ON Transactions(customer_id);
        CREATE INDEX IF NOT EXISTS idx_transactions_country ON Transactions(country);
        """
        with self.connect() as conn:
            conn.executescript(schema_sql)

    def insert_transactions_batch(self, df: pd.DataFrame, batch_size: int = 2000) -> Dict[str, int]:
        """Batch-insert products, customers, and transactions while preventing duplicate rows."""
        if df.empty:
            return {"inserted_transactions": 0, "skipped_duplicates": 0}

        self.initialize_schema()

        products_df = (
            df.sort_values("InvoiceDate")
            .groupby("StockCode", as_index=False)
            .agg({"Description": "last", "UnitPrice": "mean"})
        )
        product_rows = [
            (str(r.StockCode), str(r.Description), float(round(r.UnitPrice, 4)))
            for r in products_df.itertuples(index=False)
        ]

        customers_df = (
            df.sort_values("InvoiceDate")
            .groupby("CustomerID", as_index=False)
            .agg({"Country": "last"})
        )
        customer_rows = [
            (str(r.CustomerID), str(r.Country))
            for r in customers_df.itertuples(index=False)
        ]

        iso_dates = pd.to_datetime(df["InvoiceDate"]).dt.strftime("%Y-%m-%d %H:%M:%S")
        tx_rows = list(
            zip(
                df["InvoiceNo"].astype(str),
                df["StockCode"].astype(str),
                df["CustomerID"].astype(str),
                df["Quantity"].astype(int),
                df["UnitPrice"].astype(float).round(4),
                df["TotalRevenue"].astype(float).round(2),
                iso_dates,
                df["Country"].astype(str),
            )
        )

        with self.connect() as conn:
            before_count = conn.execute("SELECT COUNT(*) FROM Transactions").fetchone()[0]

            conn.executemany(
                """
                INSERT INTO Products (stock_code, description, unit_price)
                VALUES (?, ?, ?)
                ON CONFLICT(stock_code) DO UPDATE SET
                    description = excluded.description,
                    unit_price = excluded.unit_price
                """,
                product_rows,
            )

            conn.executemany(
                """
                INSERT INTO Customers (customer_id, country)
                VALUES (?, ?)
                ON CONFLICT(customer_id) DO UPDATE SET
                    country = excluded.country
                """,
                customer_rows,
            )

            for idx in range(0, len(tx_rows), batch_size):
                chunk = tx_rows[idx : idx + batch_size]
                conn.executemany(
                    """
                    INSERT OR IGNORE INTO Transactions (
                        invoice_no, stock_code, customer_id, quantity,
                        unit_price, total_revenue, invoice_date, country
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    chunk,
                )

            after_count = conn.execute("SELECT COUNT(*) FROM Transactions").fetchone()[0]

        inserted = int(after_count - before_count)
        skipped = int(len(tx_rows) - inserted)
        return {"inserted_transactions": inserted, "skipped_duplicates": skipped}

    def get_table_counts(self) -> Dict[str, int]:
        """Return row counts for Transactions, Products, and Customers."""
        if not self.db_path.exists():
            return {"transactions": 0, "products": 0, "customers": 0}
        with self.connect() as conn:
            tx = conn.execute("SELECT COUNT(*) FROM Transactions").fetchone()[0]
            pr = conn.execute("SELECT COUNT(*) FROM Products").fetchone()[0]
            cu = conn.execute("SELECT COUNT(*) FROM Customers").fetchone()[0]
        return {"transactions": int(tx), "products": int(pr), "customers": int(cu)}

    @staticmethod
    def _build_filters(
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        stock_code: Optional[str] = None,
    ) -> Tuple[str, List[Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if start_date:
            clauses.append("date(t.invoice_date) >= date(?)")
            params.append(start_date)
        if end_date:
            clauses.append("date(t.invoice_date) <= date(?)")
            params.append(end_date)
        if stock_code and stock_code != "ALL":
            clauses.append("t.stock_code = ?")
            params.append(stock_code)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, params

    def get_summary_kpis(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        stock_code: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Compute core sales KPIs using SQL aggregation."""
        where_sql, params = self._build_filters(start_date, end_date, stock_code)
        sql = f"""
        SELECT
            COALESCE(SUM(t.total_revenue), 0.0) AS total_revenue,
            COUNT(DISTINCT t.invoice_no) AS total_orders,
            COUNT(DISTINCT t.customer_id) AS total_customers,
            COALESCE(SUM(t.quantity), 0) AS total_units_sold,
            COUNT(*) AS total_line_items,
            MIN(date(t.invoice_date)) AS min_date,
            MAX(date(t.invoice_date)) AS max_date
        FROM Transactions t
        {where_sql}
        """
        repeat_sql = f"""
        SELECT COUNT(*) AS repeat_customers
        FROM (
            SELECT t.customer_id
            FROM Transactions t
            {where_sql}
            GROUP BY t.customer_id
            HAVING COUNT(DISTINCT t.invoice_no) >= 2
        )
        """
        monthly_sql = f"""
        SELECT
            strftime('%Y-%m', t.invoice_date) AS month,
            COALESCE(SUM(t.total_revenue), 0.0) AS revenue
        FROM Transactions t
        {where_sql}
        GROUP BY month
        ORDER BY month ASC
        """
        with self.connect() as conn:
            row = conn.execute(sql, params).fetchone()
            repeat_row = conn.execute(repeat_sql, params).fetchone()
            monthly_rows = conn.execute(monthly_sql, params).fetchall()

        total_revenue = float(row["total_revenue"] or 0.0)
        total_orders = int(row["total_orders"] or 0)
        total_customers = int(row["total_customers"] or 0)
        total_units_sold = int(row["total_units_sold"] or 0)
        repeat_customers = int(repeat_row["repeat_customers"] or 0)

        aov = total_revenue / total_orders if total_orders > 0 else 0.0
        repeat_rate = (repeat_customers / total_customers * 100.0) if total_customers > 0 else 0.0
        arpc = total_revenue / total_customers if total_customers > 0 else 0.0

        monthly_growth = 0.0
        if len(monthly_rows) >= 2:
            prev_rev = float(monthly_rows[-2]["revenue"] or 0.0)
            curr_rev = float(monthly_rows[-1]["revenue"] or 0.0)
            if prev_rev > 0:
                monthly_growth = ((curr_rev - prev_rev) / prev_rev) * 100.0

        return {
            "total_revenue": round(total_revenue, 2),
            "total_orders": total_orders,
            "total_customers": total_customers,
            "total_units_sold": total_units_sold,
            "total_line_items": int(row["total_line_items"] or 0),
            "average_order_value": round(aov, 2),
            "repeat_purchase_rate": round(repeat_rate, 2),
            "monthly_revenue_growth": round(monthly_growth, 2),
            "average_revenue_per_customer": round(arpc, 2),
            "min_date": row["min_date"],
            "max_date": row["max_date"],
        }

    def get_sales_trends(
        self,
        freq: str = "monthly",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        stock_code: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return weekly or monthly revenue, order count, and units sold."""
        where_sql, params = self._build_filters(start_date, end_date, stock_code)
        period_expr = (
            "strftime('%Y-W%W', t.invoice_date)"
            if freq.lower() == "weekly"
            else "strftime('%Y-%m', t.invoice_date)"
        )
        sql = f"""
        SELECT
            {period_expr} AS period,
            MIN(date(t.invoice_date)) AS period_start,
            ROUND(COALESCE(SUM(t.total_revenue), 0.0), 2) AS revenue,
            COUNT(DISTINCT t.invoice_no) AS orders,
            COALESCE(SUM(t.quantity), 0) AS units_sold
        FROM Transactions t
        {where_sql}
        GROUP BY period
        ORDER BY period_start ASC
        """
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_top_products(
        self,
        limit: int = 10,
        sort_by: str = "revenue",
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return top products ordered by revenue or units_sold."""
        where_sql, params = self._build_filters(start_date, end_date, None)
        order_col = "units_sold" if sort_by == "units" else "revenue"
        sql = f"""
        SELECT
            t.stock_code,
            p.description,
            ROUND(COALESCE(SUM(t.total_revenue), 0.0), 2) AS revenue,
            COALESCE(SUM(t.quantity), 0) AS units_sold,
            COUNT(DISTINCT t.invoice_no) AS orders,
            ROUND(AVG(t.unit_price), 2) AS avg_unit_price
        FROM Transactions t
        JOIN Products p ON t.stock_code = p.stock_code
        {where_sql}
        GROUP BY t.stock_code, p.description
        ORDER BY {order_col} DESC
        LIMIT ?
        """
        params.append(int(limit))
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_revenue_by_country(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        stock_code: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return revenue, order count, and customer count grouped by country."""
        where_sql, params = self._build_filters(start_date, end_date, stock_code)
        sql = f"""
        SELECT
            t.country,
            ROUND(COALESCE(SUM(t.total_revenue), 0.0), 2) AS revenue,
            COUNT(DISTINCT t.invoice_no) AS orders,
            COUNT(DISTINCT t.customer_id) AS customers,
            COALESCE(SUM(t.quantity), 0) AS units_sold
        FROM Transactions t
        {where_sql}
        GROUP BY t.country
        ORDER BY revenue DESC
        """
        with self.connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]

    def get_products_list(self) -> List[Dict[str, Any]]:
        """Return all products ordered by total revenue descending."""
        sql = """
        SELECT
            p.stock_code,
            p.description,
            ROUND(p.unit_price, 2) AS unit_price,
            COALESCE(SUM(t.quantity), 0) AS total_units_sold,
            ROUND(COALESCE(SUM(t.total_revenue), 0.0), 2) AS total_revenue
        FROM Products p
        LEFT JOIN Transactions t ON p.stock_code = t.stock_code
        GROUP BY p.stock_code, p.description, p.unit_price
        ORDER BY total_revenue DESC
        """
        with self.connect() as conn:
            rows = conn.execute(sql).fetchall()
        return [dict(r) for r in rows]

    def get_customer_rfm_base(self) -> pd.DataFrame:
        """Fetch customer-level recency, frequency, and monetary metrics from SQL."""
        sql = """
        WITH max_dt AS (
            SELECT MAX(date(invoice_date)) AS ref_date FROM Transactions
        )
        SELECT
            t.customer_id,
            c.country,
            CAST(julianday((SELECT ref_date FROM max_dt)) - julianday(MAX(date(t.invoice_date))) AS INTEGER) AS recency_days,
            COUNT(DISTINCT t.invoice_no) AS frequency,
            ROUND(SUM(t.total_revenue), 2) AS monetary,
            SUM(t.quantity) AS total_units,
            MIN(date(t.invoice_date)) AS first_purchase_date,
            MAX(date(t.invoice_date)) AS last_purchase_date
        FROM Transactions t
        JOIN Customers c ON t.customer_id = c.customer_id
        GROUP BY t.customer_id, c.country
        ORDER BY monetary DESC
        """
        with self.connect() as conn:
            return pd.read_sql_query(sql, conn)

    def get_product_demand_trends(self) -> pd.DataFrame:
        """Return recent vs prior 8-week demand per product for rule-based recommendations."""
        sql = """
        SELECT
            t.stock_code,
            p.description,
            date(t.invoice_date) AS tx_date,
            t.quantity,
            t.total_revenue
        FROM Transactions t
        JOIN Products p ON t.stock_code = p.stock_code
        """
        with self.connect() as conn:
            return pd.read_sql_query(sql, conn)

    def get_weekly_product_demand(self, stock_codes: Optional[List[str]] = None) -> pd.DataFrame:
        """Return raw date and quantity per product for weekly time-series resampling."""
        if stock_codes:
            placeholders = ",".join("?" for _ in stock_codes)
            sql = f"""
            SELECT
                t.stock_code,
                p.description,
                date(t.invoice_date) AS tx_date,
                SUM(t.quantity) AS units_sold,
                ROUND(SUM(t.total_revenue), 2) AS revenue
            FROM Transactions t
            JOIN Products p ON t.stock_code = p.stock_code
            WHERE t.stock_code IN ({placeholders})
            GROUP BY t.stock_code, p.description, date(t.invoice_date)
            ORDER BY t.stock_code, tx_date
            """
            params = list(stock_codes)
        else:
            sql = """
            SELECT
                t.stock_code,
                p.description,
                date(t.invoice_date) AS tx_date,
                SUM(t.quantity) AS units_sold,
                ROUND(SUM(t.total_revenue), 2) AS revenue
            FROM Transactions t
            JOIN Products p ON t.stock_code = p.stock_code
            GROUP BY t.stock_code, p.description, date(t.invoice_date)
            ORDER BY t.stock_code, tx_date
            """
            params = []

        with self.connect() as conn:
            return pd.read_sql_query(sql, conn, params=params)
