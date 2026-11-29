"""Unit tests for hot/recent-first evidence queue, v3 migration, caps, and stale pruning."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import json
import logging
import sqlite3
import sys
import types
from pathlib import Path

import pytest

# Lightweight optional stubs when running unit tests outside the AstrBot container
if "aiosqlite" not in sys.modules and importlib.util.find_spec("aiosqlite") is None:
    sys.modules["aiosqlite"] = types.ModuleType("aiosqlite")

if "astrbot" not in sys.modules and importlib.util.find_spec("astrbot") is None:
    _astrbot = types.ModuleType("astrbot")
    _astrbot_api = types.ModuleType("astrbot.api")
    _astrbot_api.logger = logging.getLogger("astrbot.test")
    _astrbot.api = _astrbot_api
    sys.modules["astrbot"] = _astrbot
    sys.modules["astrbot.api"] = _astrbot_api

# Ensure staging root is importable as a package named `astrbot_plugin_dynamics_memory`
STAGING_ROOT = Path(__file__).resolve().parents[1]
PKG_NAME = "astrbot_plugin_dynamics_memory"
if PKG_NAME not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        PKG_NAME,
        STAGING_ROOT / "__init__.py"
        if (STAGING_ROOT / "__init__.py").exists()
        else None,
        submodule_search_locations=[str(STAGING_ROOT)],
    )
    pkg = types.ModuleType(PKG_NAME)
    pkg.__path__ = [str(STAGING_ROOT)]
    sys.modules[PKG_NAME] = pkg

from astrbot_plugin_dynamics_memory.core.evidence_view import EvidenceViewService
from astrbot_plugin_dynamics_memory.storage.evidence_sidecar import (
    DEFAULT_MAX_PENDING_PER_SCOPE,
    DEFAULT_PER_SCOPE_HOURLY_LIMIT,
    DEFAULT_STALE_QUEUE_DAYS,
    QUEUE_PRIORITY_HOT,
    QUEUE_PRIORITY_NORMAL,
    SCHEMA_VERSION,
    EvidenceSidecar,
)


def _scope_key(scope: dict) -> str:
    return "|".join(
        str(scope.get(k, "")) for k in ("platform", "umo", "persona_id", "instance_id")
    )


def _make_scope(umo: str = "group:1001", persona: str = "p1") -> dict:
    return {
        "platform": "aiocqhttp",
        "umo": umo,
        "persona_id": persona,
        "instance_id": "inst1",
    }


def _make_descriptor(
    material_id: str,
    scope: dict,
    *,
    position: int = 0,
    text: str | None = None,
    correction_revision: int = 0,
) -> dict:
    sk = _scope_key(scope)
    body = text or f"content-{material_id}"
    text_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
    return {
        "material_id": material_id,
        "scope_key": sk,
        "material_kind": "host_record_only",
        "role": "user",
        "conversation_id": f"conv-{scope['umo']}",
        "snapshot_fingerprint": "snap-1",
        "position": position,
        "source_family_id": "",
        "text_hash": text_hash,
        "projection_key": "proj-v1",
        "card_version": "card-v1",
        "correction_revision": correction_revision,
        "source_locator": {
            "kind": "host_history",
            "scope": dict(scope),
            "purpose": "reply",
            "position": position,
        },
    }


def _make_ready_atom(descriptor: dict, claim: str = "Verified fact") -> dict:
    mid = descriptor["material_id"]
    aid = "atm1:" + hashlib.sha256(f"{mid}:{claim}".encode("utf-8")).hexdigest()
    return {
        "atom_id": aid,
        "kind": "utterance_fact",
        "status": "verified_utterance",
        "claim": claim,
        "root_evidence_ids": [],
        "root_material_ids": [mid],
        "source_refs": [
            {
                "material_id": mid,
                "source_status": "host_record_only",
                "text_hash": descriptor["text_hash"],
            }
        ],
    }


def _create_legacy_v3_db(db_path: Path, scope: dict, now: float) -> tuple[str, str]:
    """Create a pre-priority v3 sidecar DB (without `priority` column on queue)."""
    sk = _scope_key(scope)
    old_mid = "mat1:legacy_backlog_1"
    ready_mid = "mat1:legacy_ready_1"
    old_desc = _make_descriptor(old_mid, scope, position=1)
    ready_desc = _make_descriptor(ready_mid, scope, position=2)
    ready_atom = _make_ready_atom(ready_desc, "Important preserved memory")

    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(
            """
            CREATE TABLE evidence_schema (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                schema_version INTEGER NOT NULL,
                retry_extension_version INTEGER NOT NULL DEFAULT 0
            );
            INSERT INTO evidence_schema(singleton, schema_version, retry_extension_version)
            VALUES (1, 3, 1);

            CREATE TABLE evidence_materials (
                material_id TEXT PRIMARY KEY,
                scope_key TEXT NOT NULL,
                material_kind TEXT NOT NULL,
                role TEXT NOT NULL,
                conversation_id TEXT NOT NULL,
                snapshot_fingerprint TEXT NOT NULL,
                source_position INTEGER NOT NULL,
                source_family_id TEXT NOT NULL DEFAULT '',
                text_hash TEXT NOT NULL,
                projection_key TEXT NOT NULL,
                card_version TEXT NOT NULL,
                status TEXT NOT NULL,
                diagnostics_code TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                attempt_count INTEGER NOT NULL DEFAULT 0,
                next_attempt_at REAL NOT NULL DEFAULT 0,
                outcome_code TEXT NOT NULL DEFAULT ''
            );

            CREATE TABLE evidence_atoms (
                atom_id TEXT PRIMARY KEY,
                scope_key TEXT NOT NULL,
                material_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                status TEXT NOT NULL,
                root_ids_json TEXT NOT NULL,
                root_material_ids_json TEXT NOT NULL DEFAULT '[]',
                atom_json TEXT NOT NULL,
                revision INTEGER NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE evidence_corrections (
                correction_id TEXT PRIMARY KEY,
                scope_key TEXT NOT NULL,
                correction_revision INTEGER NOT NULL,
                target_id TEXT NOT NULL,
                action TEXT NOT NULL,
                replacement_atom_id TEXT,
                affected_ids_json TEXT NOT NULL,
                reason TEXT NOT NULL,
                action_id TEXT,
                created_at REAL NOT NULL,
                UNIQUE(scope_key, correction_revision),
                UNIQUE(scope_key, action_id)
            );

            CREATE TABLE evidence_scope_revisions (
                scope_key TEXT PRIMARY KEY,
                correction_revision INTEGER NOT NULL
            );

            CREATE TABLE evidence_derivation_queue (
                material_id TEXT PRIMARY KEY,
                scope_key TEXT NOT NULL,
                umo TEXT NOT NULL DEFAULT '',
                source_locator_json TEXT NOT NULL,
                correction_revision INTEGER NOT NULL,
                projection_key TEXT NOT NULL,
                text_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                available_at REAL NOT NULL,
                lease_id TEXT NOT NULL DEFAULT '',
                lease_until REAL NOT NULL DEFAULT 0,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );

            CREATE TABLE evidence_queue_admissions (
                admission_id INTEGER PRIMARY KEY AUTOINCREMENT,
                scope_key TEXT NOT NULL,
                material_id TEXT NOT NULL,
                admitted_at REAL NOT NULL
            );

            CREATE TABLE evidence_queue_cursor (
                singleton INTEGER PRIMARY KEY CHECK(singleton=1),
                last_scope_key TEXT NOT NULL DEFAULT ''
            );
            INSERT INTO evidence_queue_cursor(singleton, last_scope_key) VALUES (1, '');
            """
        )
        for d, st, ts in (
            (old_desc, "queued", now - 3600),
            (ready_desc, "ready", now - 7200),
        ):
            conn.execute(
                """INSERT INTO evidence_materials(
                    material_id,scope_key,material_kind,role,conversation_id,snapshot_fingerprint,
                    source_position,source_family_id,text_hash,projection_key,card_version,
                    status,diagnostics_code,created_at,updated_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'',?,?)""",
                (
                    d["material_id"],
                    sk,
                    d["material_kind"],
                    d["role"],
                    d["conversation_id"],
                    d["snapshot_fingerprint"],
                    d["position"],
                    "",
                    d["text_hash"],
                    d["projection_key"],
                    d["card_version"],
                    st,
                    ts,
                    ts,
                ),
            )
        conn.execute(
            """INSERT INTO evidence_atoms(
                atom_id,scope_key,material_id,kind,status,root_ids_json,root_material_ids_json,
                atom_json,revision,created_at,updated_at
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
            (
                ready_atom["atom_id"],
                sk,
                ready_mid,
                ready_atom["kind"],
                ready_atom["status"],
                "[]",
                json.dumps([ready_mid]),
                json.dumps(ready_atom),
                0,
                now - 7200,
                now - 7200,
            ),
        )
        conn.execute(
            """INSERT INTO evidence_derivation_queue(
                material_id,scope_key,umo,source_locator_json,correction_revision,
                projection_key,text_hash,status,available_at,lease_id,lease_until,created_at,updated_at
            ) VALUES (?,?,?,?,?,?,?,'queued',?,'',0,?,?)""",
            (
                old_mid,
                sk,
                scope["umo"],
                json.dumps(old_desc["source_locator"]),
                0,
                old_desc["projection_key"],
                old_desc["text_hash"],
                now - 3600,
                now - 3600,
                now - 3600,
            ),
        )
        conn.commit()
    finally:
        conn.close()
    return old_mid, ready_atom["atom_id"]


# =============================================================================
# 1. Hot / Recent-First Claim Ordering & Round-Robin Fairness
# =============================================================================


def test_hot_recent_first_claim_order_and_readmission_boost(tmp_path: Path):
    async def run():
        sidecar = EvidenceSidecar(tmp_path / "sidecar.sqlite3")
        await sidecar.initialize()
        try:
            scope = _make_scope("group:hot")
            t0 = 1_700_000_000.0
            d_old = _make_descriptor("mat1:old", scope, position=1)
            d_mid = _make_descriptor("mat1:mid", scope, position=2)
            d_new = _make_descriptor("mat1:new", scope, position=3)
            d_hot = _make_descriptor("mat1:hot", scope, position=4)

            for d in (d_old, d_mid, d_new, d_hot):
                await sidecar.upsert_material(d)

            assert (
                await sidecar.admit_material_job(d_old, now=t0 - 300, priority=0)
                == "queued"
            )
            assert (
                await sidecar.admit_material_job(d_mid, now=t0 - 200, priority=0)
                == "queued"
            )
            assert (
                await sidecar.admit_material_job(d_new, now=t0 - 100, priority=0)
                == "queued"
            )
            # Hot item has an older timestamp than d_new, yet higher priority wins!
            assert (
                await sidecar.admit_material_job(
                    d_hot, now=t0 - 250, priority=QUEUE_PRIORITY_HOT
                )
                == "queued"
            )

            # 1st claim: highest priority wins (d_hot)
            batch1 = await sidecar.claim_due_materials(now=t0, batch_size=4)
            assert [j["material_id"] for j in batch1] == ["mat1:hot"]
            assert batch1[0]["priority"] == QUEUE_PRIORITY_HOT

            # Re-admit d_old with hot priority -> should jump ahead of d_new and d_mid
            assert (
                await sidecar.admit_material_job(
                    d_old, now=t0 + 1, priority=QUEUE_PRIORITY_HOT
                )
                == "duplicate"
            )
            batch2 = await sidecar.claim_due_materials(now=t0 + 2, batch_size=4)
            assert [j["material_id"] for j in batch2] == ["mat1:old"]

            # Next claim among remaining normal-priority rows: most recent (d_new) beats d_mid
            batch3 = await sidecar.claim_due_materials(now=t0 + 3, batch_size=4)
            assert [j["material_id"] for j in batch3] == ["mat1:new"]

            batch4 = await sidecar.claim_due_materials(now=t0 + 4, batch_size=4)
            assert [j["material_id"] for j in batch4] == ["mat1:mid"]
        finally:
            await sidecar.close()

    asyncio.run(run())


def test_hot_deferred_preempts_stale_queued_at_capacity(tmp_path: Path):
    """When queue_size is full of stale queued rows, a hot deferred item is claimed first."""

    async def run():
        sidecar = EvidenceSidecar(tmp_path / "sidecar.sqlite3")
        await sidecar.initialize()
        try:
            scope = _make_scope("group:cap")
            t0 = 1_700_000_000.0
            d1 = _make_descriptor("mat1:stale_1", scope, position=1)
            d2 = _make_descriptor("mat1:stale_2", scope, position=2)
            d_hot = _make_descriptor("mat1:hot_deferred", scope, position=3)
            for d in (d1, d2, d_hot):
                await sidecar.upsert_material(d)

            assert (
                await sidecar.admit_material_job(d1, now=t0 - 100, queue_size=2)
                == "queued"
            )
            assert (
                await sidecar.admit_material_job(d2, now=t0 - 50, queue_size=2)
                == "queued"
            )
            # Queue is at capacity (2): hot item lands as deferred with high priority
            assert (
                await sidecar.admit_material_job(
                    d_hot, now=t0, queue_size=2, priority=QUEUE_PRIORITY_HOT
                )
                == "deferred"
            )

            # Claim should preempt stale queued item and claim d_hot first while keeping active <= 2
            claimed = await sidecar.claim_due_materials(
                now=t0 + 1, queue_size=2, batch_size=4
            )
            assert [j["material_id"] for j in claimed] == ["mat1:hot_deferred"]

            with sqlite3.connect(str(sidecar.path)) as conn:
                active = conn.execute(
                    "SELECT COUNT(*) FROM evidence_derivation_queue WHERE status IN ('queued','leased')"
                ).fetchone()[0]
                assert active <= 2
        finally:
            await sidecar.close()

    asyncio.run(run())


def test_hot_first_preserves_multi_scope_round_robin(tmp_path: Path):
    async def run():
        sidecar = EvidenceSidecar(tmp_path / "sidecar.sqlite3")
        await sidecar.initialize()
        try:
            t0 = 1_700_000_000.0
            s_a = _make_scope("group:a")
            s_b = _make_scope("group:b")
            a_old = _make_descriptor("mat1:a_old", s_a, position=1)
            a_new = _make_descriptor("mat1:a_new", s_a, position=2)
            b_old = _make_descriptor("mat1:b_old", s_b, position=1)
            b_new = _make_descriptor("mat1:b_new", s_b, position=2)
            for d in (a_old, a_new, b_old, b_new):
                await sidecar.upsert_material(d)

            await sidecar.admit_material_job(a_old, now=t0 - 100)
            await sidecar.admit_material_job(a_new, now=t0 - 10)
            await sidecar.admit_material_job(b_old, now=t0 - 100)
            await sidecar.admit_material_job(b_new, now=t0 - 10)

            # Batch of 1 alternates scopes fairly while picking newest within each scope
            c1 = await sidecar.claim_due_materials(now=t0, batch_size=1)
            c2 = await sidecar.claim_due_materials(now=t0 + 1, batch_size=1)
            c3 = await sidecar.claim_due_materials(now=t0 + 2, batch_size=1)
            c4 = await sidecar.claim_due_materials(now=t0 + 3, batch_size=1)
            assert [c1[0]["material_id"], c2[0]["material_id"]] == [
                "mat1:a_new",
                "mat1:b_new",
            ]
            assert [c3[0]["material_id"], c4[0]["material_id"]] == [
                "mat1:a_old",
                "mat1:b_old",
            ]
        finally:
            await sidecar.close()

    asyncio.run(run())


# =============================================================================
# 2. Backwards-Compatible v3 Schema Migration
# =============================================================================


def test_v3_migration_adds_priority_column_and_preserves_old_reader_compat(
    tmp_path: Path,
):
    async def run():
        db_path = tmp_path / "legacy_v3.sqlite3"
        scope = _make_scope("group:migrate")
        now = 1_700_000_000.0
        old_mid, ready_atom_id = _create_legacy_v3_db(db_path, scope, now)

        # Verify legacy DB lacks `priority` before migration
        with sqlite3.connect(str(db_path)) as conn:
            cols = {
                r[1]
                for r in conn.execute("PRAGMA table_info(evidence_derivation_queue)")
            }
            assert "priority" not in cols

        sidecar = EvidenceSidecar(db_path)
        await sidecar.initialize()
        try:
            with sqlite3.connect(str(db_path)) as conn:
                # Schema version must stay at 3 for rollback/old-reader compatibility
                ver = conn.execute(
                    "SELECT schema_version FROM evidence_schema WHERE singleton=1"
                ).fetchone()[0]
                assert int(ver) == SCHEMA_VERSION == 3

                cols = {
                    r[1]
                    for r in conn.execute(
                        "PRAGMA table_info(evidence_derivation_queue)"
                    )
                }
                assert "priority" in cols

                # Existing queue row migrated cleanly with priority=0
                prio = conn.execute(
                    "SELECT priority FROM evidence_derivation_queue WHERE material_id=?",
                    (old_mid,),
                ).fetchone()[0]
                assert int(prio) == 0

                # Old v3 reader explicit-column query still works cleanly
                old_reader_row = conn.execute(
                    "SELECT material_id,scope_key,umo,source_locator_json,correction_revision,"
                    "projection_key,text_hash,status,available_at,lease_id,lease_until,created_at,updated_at "
                    "FROM evidence_derivation_queue WHERE material_id=?",
                    (old_mid,),
                ).fetchone()
                assert old_reader_row is not None
                assert old_reader_row[0] == old_mid

            # Existing READY atom must be untouched
            atoms = await sidecar.list_atoms(_scope_key(scope), limit=10)
            assert [a["atom_id"] for a in atoms] == [ready_atom_id]

            # Newly admitted hot item beats the migrated legacy queue row
            new_desc = _make_descriptor("mat1:post_migration_hot", scope, position=3)
            await sidecar.upsert_material(new_desc)
            await sidecar.admit_material_job(
                new_desc, now=now + 10, priority=QUEUE_PRIORITY_HOT
            )

            claimed = await sidecar.claim_due_materials(now=now + 20, batch_size=1)
            assert [j["material_id"] for j in claimed] == ["mat1:post_migration_hot"]
        finally:
            await sidecar.close()

    asyncio.run(run())


# =============================================================================
# 3. Configurable Hourly Throughput (default 60) & Per-Scope Pending Cap (500)
# =============================================================================


def test_evidence_view_service_defaults_and_overrides(tmp_path: Path):
    sidecar = EvidenceSidecar(tmp_path / "sidecar.sqlite3")
    svc_default = EvidenceViewService(sidecar=sidecar, scope_key_fn=_scope_key)
    assert svc_default.per_scope_hourly_limit == DEFAULT_PER_SCOPE_HOURLY_LIMIT == 60
    assert svc_default.max_pending_per_scope == DEFAULT_MAX_PENDING_PER_SCOPE == 500
    assert svc_default.stale_queue_days == DEFAULT_STALE_QUEUE_DAYS == 7

    svc_custom = EvidenceViewService(
        sidecar=sidecar,
        scope_key_fn=_scope_key,
        per_scope_hourly_limit=90,
        max_pending_per_scope=250,
        stale_queue_days=5,
    )
    assert svc_custom.per_scope_hourly_limit == 90
    assert svc_custom.max_pending_per_scope == 250
    assert svc_custom.stale_queue_days == 5


def test_default_hourly_limit_60_and_preserves_backlog_updated_at(tmp_path: Path):
    async def run():
        sidecar = EvidenceSidecar(tmp_path / "sidecar.sqlite3")
        await sidecar.initialize()
        try:
            scope = _make_scope("group:hourly")
            t0 = 1_700_000_000.0
            # Admit 62 materials: 60 should be claimable under default limit=60, 61st deferred
            for i in range(62):
                d = _make_descriptor(f"mat1:h_{i:03d}", scope, position=i)
                await sidecar.upsert_material(d)
                await sidecar.admit_material_job(
                    d,
                    now=t0 - (62 - i) * 10,
                    queue_size=128,
                    max_pending_per_scope=500,
                )

            claimed_ids = []
            for step in range(60):
                batch = await sidecar.claim_due_materials(
                    now=t0 + step * 0.1, batch_size=1
                )
                assert len(batch) == 1
                claimed_ids.append(batch[0]["material_id"])
            assert len(claimed_ids) == 60

            # Capture updated_at of remaining oldest row before hitting hourly limit
            with sqlite3.connect(str(sidecar.path)) as conn:
                before_ts = conn.execute(
                    "SELECT updated_at FROM evidence_derivation_queue WHERE material_id='mat1:h_000'"
                ).fetchone()[0]

            # 61st claim within the same hour must be rate-limited (returns [])
            blocked = await sidecar.claim_due_materials(now=t0 + 10.0, batch_size=1)
            assert blocked == []

            # Hourly-limit deferral must NOT clobber updated_at of backlog rows
            with sqlite3.connect(str(sidecar.path)) as conn:
                after_ts = conn.execute(
                    "SELECT updated_at FROM evidence_derivation_queue WHERE material_id='mat1:h_000'"
                ).fetchone()[0]
                assert after_ts == before_ts
        finally:
            await sidecar.close()

    asyncio.run(run())


def test_max_pending_per_scope_trims_oldest_deferred_and_owner_wait(tmp_path: Path):
    async def run():
        sidecar = EvidenceSidecar(tmp_path / "sidecar.sqlite3")
        await sidecar.initialize()
        try:
            scope_a = _make_scope("group:trim_a")
            scope_b = _make_scope("group:trim_b")
            t0 = 1_700_000_000.0

            # Put 2 items in scope_b to ensure cross-scope isolation during trimming
            for i in range(2):
                db = _make_descriptor(f"mat1:b_{i}", scope_b, position=i)
                await sidecar.upsert_material(db)
                await sidecar.admit_material_job(
                    db,
                    now=t0 - 1000 + i,
                    queue_size=1,
                    owner_ready=False,
                    max_pending_per_scope=5,
                )

            # Admit 10 owner_wait/deferred items into scope_a with max_pending_per_scope=4
            for i in range(10):
                da = _make_descriptor(f"mat1:a_{i:02d}", scope_a, position=i)
                await sidecar.upsert_material(da)
                # Give item 0 a hot priority so it survives trimming despite being oldest
                prio = QUEUE_PRIORITY_HOT if i == 0 else QUEUE_PRIORITY_NORMAL
                await sidecar.admit_material_job(
                    da,
                    now=t0 + i * 10,
                    queue_size=1,
                    owner_ready=(i % 2 == 0),
                    priority=prio,
                    max_pending_per_scope=4,
                )

            with sqlite3.connect(str(sidecar.path)) as conn:
                a_rows = conn.execute(
                    "SELECT material_id FROM evidence_derivation_queue WHERE scope_key=? ORDER BY material_id",
                    (_scope_key(scope_a),),
                ).fetchall()
                b_rows = conn.execute(
                    "SELECT material_id FROM evidence_derivation_queue WHERE scope_key=?",
                    (_scope_key(scope_b),),
                ).fetchall()

            a_ids = {r[0] for r in a_rows}
            assert len(a_ids) == 4
            # Hot item a_00 + newest items survive; oldest normal rows were trimmed
            assert "mat1:a_00" in a_ids
            assert "mat1:a_09" in a_ids
            assert "mat1:a_01" not in a_ids
            assert "mat1:a_02" not in a_ids
            # Other scope completely untouched
            assert len(b_rows) == 2
        finally:
            await sidecar.close()

    asyncio.run(run())


# =============================================================================
# 4. Stale `owner_wait` / `deferred` Pruning & READY Atom Protection
# =============================================================================


def test_prune_stale_queue_purges_old_owner_wait_and_deferred_preserving_ready_atoms(
    tmp_path: Path,
):
    async def run():
        # Create a sibling conversations.db to confirm it is never touched
        conv_db = tmp_path / "conversations.db"
        with sqlite3.connect(str(conv_db)) as cconn:
            cconn.execute("CREATE TABLE messages (id INTEGER PRIMARY KEY, text TEXT)")
            cconn.execute("INSERT INTO messages(id, text) VALUES (1, 'raw user quote')")
            cconn.commit()

        sidecar = EvidenceSidecar(tmp_path / "sidecar.sqlite3")
        await sidecar.initialize()
        try:
            now = 1_700_000_000.0
            day = 86400.0
            scope = _make_scope("group:prune")
            sk = _scope_key(scope)

            # 1. Store a READY material + verified atom older than 30 days
            d_ready = _make_descriptor("mat1:ready_keep", scope, position=0)
            await sidecar.upsert_material(d_ready)
            atom = _make_ready_atom(d_ready, "User likes oolong tea")
            assert (
                await sidecar.store_atoms(d_ready, [atom], now=now - 40 * day) is True
            )

            # 2. Stale owner_wait (10 days old) -> MUST be pruned
            d_stale_ow = _make_descriptor("mat1:stale_ow", scope, position=1)
            await sidecar.upsert_material(d_stale_ow)
            await sidecar.admit_material_job(
                d_stale_ow, now=now - 10 * day, owner_ready=False
            )

            # 3. Fresh owner_wait (2 days old) -> MUST survive
            d_fresh_ow = _make_descriptor("mat1:fresh_ow", scope, position=2)
            await sidecar.upsert_material(d_fresh_ow)
            await sidecar.admit_material_job(
                d_fresh_ow, now=now - 2 * day, owner_ready=False
            )

            # 4. Stale deferred (12 days old) -> MUST be pruned
            d_stale_def = _make_descriptor("mat1:stale_def", scope, position=3)
            await sidecar.upsert_material(d_stale_def)
            await sidecar.admit_material_job(
                d_stale_def, now=now - 12 * day, queue_size=1
            )
            with sqlite3.connect(str(sidecar.path)) as conn:
                conn.execute(
                    "UPDATE evidence_derivation_queue SET status='deferred', updated_at=? WHERE material_id=?",
                    (now - 12 * day, d_stale_def["material_id"]),
                )
                conn.commit()

            # 5. Fresh deferred (1 day old) -> MUST survive
            d_fresh_def = _make_descriptor("mat1:fresh_def", scope, position=4)
            await sidecar.upsert_material(d_fresh_def)
            await sidecar.admit_material_job(
                d_fresh_def, now=now - 1 * day, queue_size=1
            )
            with sqlite3.connect(str(sidecar.path)) as conn:
                conn.execute(
                    "UPDATE evidence_derivation_queue SET status='deferred', updated_at=? WHERE material_id=?",
                    (now - 1 * day, d_fresh_def["material_id"]),
                )
                conn.commit()

            # 6. Fresh queued -> MUST survive
            d_fresh_q = _make_descriptor("mat1:fresh_q", scope, position=5)
            await sidecar.upsert_material(d_fresh_q)
            await sidecar.admit_material_job(
                d_fresh_q, now=now - 1 * day, queue_size=10
            )

            # Run prune_stale_queue via EvidenceViewService delegate
            svc = EvidenceViewService(
                sidecar=sidecar,
                scope_key_fn=_scope_key,
                stale_queue_days=7,
                max_pending_per_scope=500,
                clock=lambda: now,
            )
            stats = await svc.prune_stale_queue()
            assert stats["owner_wait_pruned"] == 1
            assert stats["deferred_pruned"] == 1
            assert stats["total_pruned"] == 2

            with sqlite3.connect(str(sidecar.path)) as conn:
                remaining = {
                    r[0]
                    for r in conn.execute(
                        "SELECT material_id FROM evidence_derivation_queue"
                    ).fetchall()
                }
            assert remaining == {"mat1:fresh_ow", "mat1:fresh_def", "mat1:fresh_q"}

            # READY evidence_atoms MUST be completely untouched
            atoms = await sidecar.list_atoms(sk, limit=10)
            assert len(atoms) == 1
            assert atoms[0]["atom_id"] == atom["atom_id"]

            # Also verify prune_old protects READY atoms & prunes stale queue with 7-day default
            d_stale_ow2 = _make_descriptor("mat1:stale_ow2", scope, position=6)
            await sidecar.upsert_material(d_stale_ow2)
            await sidecar.admit_material_job(
                d_stale_ow2, now=now - 8 * day, owner_ready=False
            )
            old_stats = await sidecar.prune_old(retention_days=30, now=now)
            assert old_stats["queue_pruned"] >= 1
            assert old_stats["atoms_pruned"] == 0

            atoms_after_prune_old = await sidecar.list_atoms(sk, limit=10)
            assert len(atoms_after_prune_old) == 1
            assert atoms_after_prune_old[0]["atom_id"] == atom["atom_id"]

            # Sibling conversations.db raw message untouched
            with sqlite3.connect(str(conv_db)) as cconn:
                msg = cconn.execute("SELECT text FROM messages WHERE id=1").fetchone()
                assert msg == ("raw user quote",)
        finally:
            await sidecar.close()

    asyncio.run(run())


def test_prune_stale_queue_inactive_umos_and_view_hot_reboost(tmp_path: Path):
    async def run():
        now = 1_700_000_000.0
        sidecar = EvidenceSidecar(tmp_path / "sidecar.sqlite3")
        active_scope = _make_scope("group:active")
        dead_scope = _make_scope("group:removed")

        async def fake_derive(materials: list[dict]) -> dict[str, list[dict]]:
            return {}

        svc = EvidenceViewService(
            sidecar=sidecar,
            scope_key_fn=_scope_key,
            derive_callback=fake_derive,
            clock=lambda: now,
            scheduler_poll_seconds=60.0,
        )
        await svc.initialize()
        try:
            # Admit one owner_wait in active_scope and one in dead_scope (both fresh)
            d_act = _make_descriptor("mat1:act_ow", active_scope, position=1)
            d_dead = _make_descriptor("mat1:dead_ow", dead_scope, position=1)
            await sidecar.upsert_material(d_act)
            await sidecar.upsert_material(d_dead)
            await sidecar.admit_material_job(d_act, now=now - 60, owner_ready=False)
            await sidecar.admit_material_job(d_dead, now=now - 60, owner_ready=False)

            stats = await sidecar.prune_stale_queue(
                stale_days=7,
                max_pending_per_scope=500,
                now=now,
                active_umos={"group:active"},
            )
            assert stats["inactive_umo_pruned"] == 1
            with sqlite3.connect(str(sidecar.path)) as conn:
                ids = {
                    r[0]
                    for r in conn.execute(
                        "SELECT material_id FROM evidence_derivation_queue"
                    ).fetchall()
                }
            assert ids == {"mat1:act_ow"}

            # Verify get_evidence_view(purpose="reply") boosts an already-deferred material to hot priority
            raw_mat = {
                "role": "user",
                "content": "We decided to visit Kyoto in autumn.",
                "position": 0,
                "conversation_id": "conv-kyoto",
                "snapshot_fingerprint": "snap-kyoto",
            }
            prepared = svc._normalize(raw_mat, active_scope, "v1", "reply", 0)
            assert prepared is not None
            desc, _ = prepared
            await sidecar.upsert_material(desc)
            await sidecar.admit_material_job(
                desc, now=now - 3600, queue_size=128, owner_ready=False, priority=0
            )

            view = await svc.get_evidence_view(
                active_scope,
                source_refs=[raw_mat],
                purpose="reply",
                card_version="v1",
                conversation_id="conv-kyoto",
                snapshot_fingerprint="snap-kyoto",
                allow_derivation=True,
            )
            assert view["available"] is True
            # Wait briefly for background _admission_worker to finish re-admitting
            if svc._admission_worker is not None:
                await svc._admission_worker

            with sqlite3.connect(str(sidecar.path)) as conn:
                row = conn.execute(
                    "SELECT priority, updated_at FROM evidence_derivation_queue WHERE material_id=?",
                    (desc["material_id"],),
                ).fetchone()
            assert row is not None
            assert int(row[0]) == QUEUE_PRIORITY_HOT
            assert float(row[1]) >= now
        finally:
            await svc.close()

    asyncio.run(run())
