from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone

from agent_app.runtime.contracts import BudgetSnapshot
from agent_app.runtime.database import RuntimeDatabase


class BudgetError(RuntimeError):
    pass


class BudgetNotConfigured(BudgetError):
    pass


class BudgetExceeded(BudgetError):
    pass


class BudgetConfigurationConflict(BudgetError):
    pass


class BudgetReservationConflict(BudgetError):
    pass


@dataclass(frozen=True)
class BudgetReservation:
    reservation_id: str
    run_id: str
    account: str
    amount: int
    consumed: int
    state: str
    idempotency_key: str
    created_at: str
    updated_at: str


class BudgetLedger:
    def __init__(self, database: RuntimeDatabase) -> None:
        self.database = database

    def configure(
        self,
        run_id: str,
        account: str,
        limit: int,
        unit: str,
    ) -> BudgetSnapshot:
        self._validate_identity(run_id, account)
        self._require_nonnegative_integer("limit", limit)
        if not unit.strip():
            raise ValueError("unit must be nonblank")
        with self.database.transaction() as connection:
            existing = connection.execute(
                "SELECT * FROM budgets WHERE run_id = ? AND account = ?",
                (run_id, account),
            ).fetchone()
            if existing is not None:
                if int(existing["limit_amount"]) != limit or existing["unit"] != unit:
                    raise BudgetConfigurationConflict(
                        f"budget {account} is already configured differently"
                    )
                return self._snapshot_from_row(existing)
            now = self._now()
            connection.execute(
                """
                INSERT INTO budgets(
                    run_id, account, limit_amount, reserved_amount,
                    consumed_amount, unit, updated_at
                ) VALUES (?, ?, ?, 0, 0, ?, ?)
                """,
                (run_id, account, limit, unit, now),
            )
            row = connection.execute(
                "SELECT * FROM budgets WHERE run_id = ? AND account = ?",
                (run_id, account),
            ).fetchone()
        return self._snapshot_from_row(row)

    def reserve(
        self,
        run_id: str,
        account: str,
        amount: int,
        reservation_id: str,
        *,
        idempotency_key: str = "",
    ) -> BudgetReservation:
        with self.database.transaction() as connection:
            return self._reserve_in_transaction(
                connection,
                run_id,
                account,
                amount,
                reservation_id,
                idempotency_key=idempotency_key,
            )

    def _reserve_in_transaction(
        self,
        connection: sqlite3.Connection,
        run_id: str,
        account: str,
        amount: int,
        reservation_id: str,
        *,
        idempotency_key: str = "",
    ) -> BudgetReservation:
        self._validate_identity(run_id, account)
        self._require_nonnegative_integer("amount", amount)
        if not reservation_id.strip():
            raise ValueError("reservation_id must be nonblank")

        existing = connection.execute(
            "SELECT * FROM budget_reservations WHERE reservation_id = ?",
            (reservation_id,),
        ).fetchone()
        if existing is None and idempotency_key:
            existing = connection.execute(
                """
                SELECT * FROM budget_reservations
                WHERE run_id = ? AND idempotency_key = ?
                """,
                (run_id, idempotency_key),
            ).fetchone()
        if existing is not None:
            if (
                existing["run_id"] != run_id
                or existing["account"] != account
                or int(existing["amount"]) != amount
                or existing["idempotency_key"] != idempotency_key
            ):
                raise BudgetReservationConflict(
                    f"reservation {reservation_id} conflicts with an existing request"
                )
            return self._reservation_from_row(existing)

        budget = connection.execute(
            "SELECT * FROM budgets WHERE run_id = ? AND account = ?",
            (run_id, account),
        ).fetchone()
        if budget is None:
            raise BudgetNotConfigured(f"budget {account} is not configured")
        now = self._now()
        cursor = connection.execute(
            """
            UPDATE budgets
            SET reserved_amount = reserved_amount + ?, updated_at = ?
            WHERE run_id = ? AND account = ?
              AND reserved_amount + consumed_amount + ? <= limit_amount
            """,
            (amount, now, run_id, account, amount),
        )
        if cursor.rowcount != 1:
            raise BudgetExceeded(f"budget {account} is exhausted")
        connection.execute(
            """
            INSERT INTO budget_reservations(
                reservation_id, run_id, account, amount, consumed_amount,
                state, idempotency_key, created_at, updated_at
            ) VALUES (?, ?, ?, ?, 0, 'reserved', ?, ?, ?)
            """,
            (
                reservation_id,
                run_id,
                account,
                amount,
                idempotency_key,
                now,
                now,
            ),
        )
        row = connection.execute(
            "SELECT * FROM budget_reservations WHERE reservation_id = ?",
            (reservation_id,),
        ).fetchone()
        return self._reservation_from_row(row)

    def settle(self, reservation_id: str, consumed: int) -> BudgetReservation:
        self._require_nonnegative_integer("consumed", consumed)
        with self.database.transaction() as connection:
            return self._settle_in_transaction(connection, reservation_id, consumed)

    def _settle_in_transaction(
        self,
        connection: sqlite3.Connection,
        reservation_id: str,
        consumed: int,
    ) -> BudgetReservation:
        self._require_nonnegative_integer("consumed", consumed)
        row = self._require_reservation(connection, reservation_id)
        if row["state"] == "settled":
            if int(row["consumed_amount"]) != consumed:
                raise BudgetReservationConflict(
                    f"reservation {reservation_id} was settled differently"
                )
            return self._reservation_from_row(row)
        if row["state"] != "reserved":
            raise BudgetReservationConflict(
                f"reservation {reservation_id} cannot be settled from {row['state']}"
            )

        reserved_amount = int(row["amount"])
        now = self._now()
        cursor = connection.execute(
            """
            UPDATE budgets
            SET reserved_amount = reserved_amount - ?,
                consumed_amount = consumed_amount + ?,
                updated_at = ?
            WHERE run_id = ? AND account = ?
              AND reserved_amount >= ?
              AND reserved_amount - ? + consumed_amount + ? <= limit_amount
            """,
            (
                reserved_amount,
                consumed,
                now,
                row["run_id"],
                row["account"],
                reserved_amount,
                reserved_amount,
                consumed,
            ),
        )
        if cursor.rowcount != 1:
            raise BudgetExceeded(f"budget {row['account']} is exhausted")
        connection.execute(
            """
            UPDATE budget_reservations
            SET amount = ?, consumed_amount = ?, state = 'settled', updated_at = ?
            WHERE reservation_id = ?
            """,
            (max(reserved_amount, consumed), consumed, now, reservation_id),
        )
        updated = self._require_reservation(connection, reservation_id)
        return self._reservation_from_row(updated)

    def release(self, reservation_id: str) -> BudgetReservation:
        with self.database.transaction() as connection:
            row = self._require_reservation(connection, reservation_id)
            if row["state"] == "released":
                return self._reservation_from_row(row)
            if row["state"] != "reserved":
                raise BudgetReservationConflict(
                    f"reservation {reservation_id} cannot be released from {row['state']}"
                )
            amount = int(row["amount"])
            now = self._now()
            connection.execute(
                """
                UPDATE budgets
                SET reserved_amount = reserved_amount - ?, updated_at = ?
                WHERE run_id = ? AND account = ? AND reserved_amount >= ?
                """,
                (amount, now, row["run_id"], row["account"], amount),
            )
            connection.execute(
                """
                UPDATE budget_reservations
                SET state = 'released', updated_at = ?
                WHERE reservation_id = ?
                """,
                (now, reservation_id),
            )
            updated = self._require_reservation(connection, reservation_id)
            return self._reservation_from_row(updated)

    def get(self, reservation_id: str) -> BudgetReservation | None:
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM budget_reservations WHERE reservation_id = ?",
                (reservation_id,),
            ).fetchone()
        return self._reservation_from_row(row) if row is not None else None

    def snapshot(self, run_id: str, account: str) -> BudgetSnapshot:
        with self.database.connection() as connection:
            row = connection.execute(
                "SELECT * FROM budgets WHERE run_id = ? AND account = ?",
                (run_id, account),
            ).fetchone()
        if row is None:
            raise BudgetNotConfigured(f"budget {account} is not configured")
        return self._snapshot_from_row(row)

    def snapshots(self, run_id: str) -> list[BudgetSnapshot]:
        with self.database.connection() as connection:
            rows = connection.execute(
                "SELECT * FROM budgets WHERE run_id = ? ORDER BY account",
                (run_id,),
            ).fetchall()
        return [self._snapshot_from_row(row) for row in rows]

    @staticmethod
    def _require_reservation(
        connection: sqlite3.Connection,
        reservation_id: str,
    ) -> sqlite3.Row:
        row = connection.execute(
            "SELECT * FROM budget_reservations WHERE reservation_id = ?",
            (reservation_id,),
        ).fetchone()
        if row is None:
            raise BudgetReservationConflict(
                f"reservation {reservation_id} does not exist"
            )
        return row

    @staticmethod
    def _snapshot_from_row(row: sqlite3.Row) -> BudgetSnapshot:
        return BudgetSnapshot(
            account=row["account"],
            limit=int(row["limit_amount"]),
            reserved=int(row["reserved_amount"]),
            consumed=int(row["consumed_amount"]),
            unit=row["unit"],
        )

    @staticmethod
    def _reservation_from_row(row: sqlite3.Row) -> BudgetReservation:
        return BudgetReservation(
            reservation_id=row["reservation_id"],
            run_id=row["run_id"],
            account=row["account"],
            amount=int(row["amount"]),
            consumed=int(row["consumed_amount"]),
            state=row["state"],
            idempotency_key=row["idempotency_key"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    @staticmethod
    def _validate_identity(run_id: str, account: str) -> None:
        if not run_id.strip():
            raise ValueError("run_id must be nonblank")
        if not account.strip():
            raise ValueError("account must be nonblank")

    @staticmethod
    def _require_nonnegative_integer(name: str, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")

    @staticmethod
    def _now() -> str:
        return datetime.now(timezone.utc).replace(microsecond=0).isoformat()
