"""Unified SQLite DDL schema for Memory, Learning, and Group Chronicle."""

from __future__ import annotations

import sqlite3

SCHEMA_STATEMENTS: tuple[str, ...] = (
    # 1. Single Unified Evidence Store (UMO-isolated)
    """
    CREATE TABLE IF NOT EXISTS evidence (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        umo TEXT NOT NULL,
        group_id TEXT NOT NULL DEFAULT '',
        persona_id TEXT NOT NULL DEFAULT '',
        sender_id TEXT NOT NULL,
        sender_name TEXT NOT NULL DEFAULT '',
        role TEXT NOT NULL DEFAULT 'user',
        text TEXT NOT NULL,
        message_id TEXT NOT NULL DEFAULT '',
        timestamp REAL NOT NULL,
        extracted INTEGER NOT NULL DEFAULT 0,
        hidden INTEGER NOT NULL DEFAULT 0,
        metadata_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_evidence_umo_ts ON evidence(umo, timestamp DESC, id DESC)",
    "CREATE INDEX IF NOT EXISTS idx_evidence_umo_pending ON evidence(umo, extracted, hidden, id)",
    "CREATE INDEX IF NOT EXISTS idx_evidence_umo_sender ON evidence(umo, sender_id, hidden)",
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS evidence_fts
    USING fts5(content, evidence_id UNINDEXED, tokenize='unicode61')
    """,
    # 2. Structured Memories (with FTS5 + compact float32 embedding BLOB + evidence_ids)
    """
    CREATE TABLE IF NOT EXISTS memories (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        umo TEXT NOT NULL,
        persona_id TEXT NOT NULL DEFAULT '',
        atom_type TEXT NOT NULL DEFAULT 'factual',
        content TEXT NOT NULL,
        entities_json TEXT NOT NULL DEFAULT '[]',
        evidence_ids_json TEXT NOT NULL DEFAULT '[]',
        importance REAL NOT NULL DEFAULT 0.5,
        confidence REAL NOT NULL DEFAULT 0.7,
        decay_type TEXT NOT NULL DEFAULT 'exponential',
        ttl_days REAL NOT NULL DEFAULT 60.0,
        reinforcement_count INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'active',
        superseded_by INTEGER,
        embedding BLOB,
        created_at REAL NOT NULL,
        last_accessed_at REAL NOT NULL,
        metadata_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_memories_umo_status ON memories(umo, status, last_accessed_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_memories_umo_persona ON memories(umo, persona_id, status)",
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts
    USING fts5(content, memory_id UNINDEXED, tokenize='unicode61')
    """,
    # 3. Single Unified Review & Rollback Queue
    """
    CREATE TABLE IF NOT EXISTS review_queue (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        umo TEXT NOT NULL,
        persona_id TEXT NOT NULL DEFAULT '',
        domain TEXT NOT NULL,
        kind TEXT NOT NULL,
        target_id TEXT NOT NULL DEFAULT '',
        title TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        before_json TEXT NOT NULL DEFAULT '{}',
        evidence_ids_json TEXT NOT NULL DEFAULT '[]',
        reason TEXT NOT NULL DEFAULT '',
        status TEXT NOT NULL DEFAULT 'pending',
        actor TEXT NOT NULL DEFAULT '',
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_review_queue_umo_status ON review_queue(umo, status, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_review_queue_domain ON review_queue(domain, status)",
    # 4. Social & Expression Learning Traits + Versioned Revisions
    """
    CREATE TABLE IF NOT EXISTS learning_traits (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        umo TEXT NOT NULL,
        persona_id TEXT NOT NULL DEFAULT '',
        member_id TEXT NOT NULL DEFAULT '',
        category TEXT NOT NULL,
        trait_key TEXT NOT NULL,
        value_json TEXT NOT NULL,
        evidence_ids_json TEXT NOT NULL DEFAULT '[]',
        revision INTEGER NOT NULL DEFAULT 1,
        status TEXT NOT NULL DEFAULT 'active',
        updated_at REAL NOT NULL,
        UNIQUE(umo, persona_id, member_id, category, trait_key)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_traits_umo_status ON learning_traits(umo, persona_id, status)",
    """
    CREATE TABLE IF NOT EXISTS learning_trait_revisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        trait_id INTEGER NOT NULL,
        revision INTEGER NOT NULL,
        value_json TEXT NOT NULL,
        evidence_ids_json TEXT NOT NULL DEFAULT '[]',
        reason TEXT NOT NULL DEFAULT '',
        actor TEXT NOT NULL DEFAULT '',
        created_at REAL NOT NULL,
        FOREIGN KEY(trait_id) REFERENCES learning_traits(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_trait_rev_trait ON learning_trait_revisions(trait_id, revision DESC)",
    # 5. Group Chronicle (Events, Culture, Volumes, Biographies, Instant Privacy Hides)
    """
    CREATE TABLE IF NOT EXISTS chronicle_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        umo TEXT NOT NULL,
        kind TEXT NOT NULL,
        title TEXT NOT NULL,
        detail TEXT NOT NULL,
        importance INTEGER NOT NULL DEFAULT 1,
        positive INTEGER NOT NULL DEFAULT 1,
        risk INTEGER NOT NULL DEFAULT 0,
        corroborated INTEGER NOT NULL DEFAULT 0,
        participants_json TEXT NOT NULL DEFAULT '[]',
        evidence_ids_json TEXT NOT NULL DEFAULT '[]',
        status TEXT NOT NULL DEFAULT 'admitted',
        event_at REAL NOT NULL,
        created_at REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_chronicle_events_umo ON chronicle_events(umo, status, event_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS chronicle_culture (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        umo TEXT NOT NULL,
        name TEXT NOT NULL,
        kind TEXT NOT NULL,
        meaning TEXT NOT NULL,
        usage TEXT NOT NULL DEFAULT '',
        aliases_json TEXT NOT NULL DEFAULT '[]',
        origin_json TEXT,
        timeline_json TEXT NOT NULL DEFAULT '[]',
        subjects_json TEXT NOT NULL DEFAULT '[]',
        evidence_ids_json TEXT NOT NULL DEFAULT '[]',
        independent_count INTEGER NOT NULL DEFAULT 0,
        risk INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'pending',
        updated_at REAL NOT NULL,
        UNIQUE(umo, name)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_chronicle_culture_umo ON chronicle_culture(umo, status)",
    """
    CREATE TABLE IF NOT EXISTS chronicle_volumes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        umo TEXT NOT NULL,
        volume_no INTEGER NOT NULL,
        title TEXT NOT NULL,
        period_start REAL NOT NULL,
        period_end REAL NOT NULL,
        style TEXT NOT NULL DEFAULT 'official',
        content TEXT NOT NULL,
        event_ids_json TEXT NOT NULL DEFAULT '[]',
        privacy_revision INTEGER NOT NULL DEFAULT 0,
        created_at REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_chronicle_volumes_umo ON chronicle_volumes(umo, volume_no DESC)",
    """
    CREATE TABLE IF NOT EXISTS chronicle_biographies (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        umo TEXT NOT NULL,
        member_id TEXT NOT NULL,
        member_name TEXT NOT NULL DEFAULT '',
        tier TEXT NOT NULL DEFAULT '小记',
        points INTEGER NOT NULL DEFAULT 0,
        event_count INTEGER NOT NULL DEFAULT 0,
        span_days REAL NOT NULL DEFAULT 0.0,
        style TEXT NOT NULL DEFAULT 'official',
        content TEXT NOT NULL,
        privacy_revision INTEGER NOT NULL DEFAULT 0,
        updated_at REAL NOT NULL,
        UNIQUE(umo, member_id, style)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS privacy_hides (
        umo TEXT NOT NULL,
        target_type TEXT NOT NULL,
        target_id TEXT NOT NULL,
        actor TEXT NOT NULL DEFAULT '',
        note TEXT NOT NULL DEFAULT '',
        created_at REAL NOT NULL,
        PRIMARY KEY(umo, target_type, target_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS privacy_meta (
        umo TEXT PRIMARY KEY,
        revision INTEGER NOT NULL DEFAULT 0,
        updated_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS memory_settings (
        key TEXT PRIMARY KEY,
        value_json TEXT NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    # 6. Group Member Social Relations & Intimacy Metrics (migrated from v1 learning.sqlite3)
    """
    CREATE TABLE IF NOT EXISTS social_relations (
        umo TEXT NOT NULL,
        member_a TEXT NOT NULL,
        member_b TEXT NOT NULL,
        score REAL NOT NULL DEFAULT 0.0,
        hits INTEGER NOT NULL DEFAULT 0,
        friendly_score REAL NOT NULL DEFAULT 0.0,
        hostile_score REAL NOT NULL DEFAULT 0.0,
        directed_hits INTEGER NOT NULL DEFAULT 0,
        reply_hits INTEGER NOT NULL DEFAULT 0,
        at_hits INTEGER NOT NULL DEFAULT 0,
        active_days INTEGER NOT NULL DEFAULT 0,
        reasons TEXT NOT NULL DEFAULT '',
        last_ts REAL NOT NULL DEFAULT 0.0,
        PRIMARY KEY(umo, member_a, member_b)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_social_relations_umo_score ON social_relations(umo, score DESC)",
    """
    CREATE TABLE IF NOT EXISTS social_members (
        umo TEXT NOT NULL,
        member_id TEXT NOT NULL,
        member_name TEXT NOT NULL DEFAULT '',
        message_count INTEGER NOT NULL DEFAULT 0,
        last_seen REAL NOT NULL DEFAULT 0.0,
        PRIMARY KEY(umo, member_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_social_members_umo_msgs ON social_members(umo, message_count DESC)",
    # 7. Utterance Feedback Loop, Expression Lessons & RL Prompt Snapshots
    """
    CREATE TABLE IF NOT EXISTS rl_prompt_snapshots (
        prompt_hash TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS utterance_feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        umo TEXT NOT NULL,
        group_id TEXT NOT NULL DEFAULT '',
        persona_id TEXT NOT NULL DEFAULT '',
        is_private INTEGER NOT NULL DEFAULT 0,
        bot_evidence_id INTEGER NOT NULL DEFAULT 0,
        bot_msg_id TEXT NOT NULL DEFAULT '',
        platform_msg_ids_json TEXT NOT NULL DEFAULT '[]',
        trigger_msg_id TEXT NOT NULL DEFAULT '',
        target_member_id TEXT NOT NULL DEFAULT '',
        target_member_name TEXT NOT NULL DEFAULT '',
        context_summary TEXT NOT NULL DEFAULT '',
        trigger_text TEXT NOT NULL DEFAULT '',
        reply_text TEXT NOT NULL,
        draft_text TEXT NOT NULL DEFAULT '',
        sent_segments_json TEXT NOT NULL DEFAULT '[]',
        vibe_mode TEXT NOT NULL DEFAULT '',
        is_direct INTEGER NOT NULL DEFAULT 0,
        is_ongoing INTEGER NOT NULL DEFAULT 0,
        replied_at REAL NOT NULL,
        window_status TEXT NOT NULL DEFAULT 'pending',
        window_closed_at REAL NOT NULL DEFAULT 0.0,
        followup_count INTEGER NOT NULL DEFAULT 0,
        reaction_summary TEXT NOT NULL DEFAULT '',
        reaction_window_json TEXT NOT NULL DEFAULT '[]',
        emoji_reactions_json TEXT NOT NULL DEFAULT '[]',
        emoji_reaction_bonus REAL NOT NULL DEFAULT 0.0,
        evidence_ids_json TEXT NOT NULL DEFAULT '[]',
        verdict TEXT NOT NULL DEFAULT '',
        signal_type TEXT NOT NULL DEFAULT '',
        is_cold_room INTEGER NOT NULL DEFAULT 0,
        confidence REAL NOT NULL DEFAULT 0.0,
        reward REAL NOT NULL DEFAULT 0.0,
        reward_breakdown_json TEXT NOT NULL DEFAULT '{}',
        tags_json TEXT NOT NULL DEFAULT '[]',
        diagnosis TEXT NOT NULL DEFAULT '',
        suggested_rewrite TEXT NOT NULL DEFAULT '',
        eval_model TEXT NOT NULL DEFAULT '',
        eval_error TEXT NOT NULL DEFAULT '',
        human_verdict TEXT NOT NULL DEFAULT '',
        human_rewrite TEXT NOT NULL DEFAULT '',
        human_note TEXT NOT NULL DEFAULT '',
        human_verified INTEGER NOT NULL DEFAULT 0,
        pinned INTEGER NOT NULL DEFAULT 0,
        status TEXT NOT NULL DEFAULT 'active',
        rl_excluded INTEGER NOT NULL DEFAULT 0,
        injected_case_ids_json TEXT NOT NULL DEFAULT '[]',
        injected_lesson_ids_json TEXT NOT NULL DEFAULT '[]',
        hit_count INTEGER NOT NULL DEFAULT 0,
        outcome_pos INTEGER NOT NULL DEFAULT 0,
        outcome_neu INTEGER NOT NULL DEFAULT 0,
        outcome_neg INTEGER NOT NULL DEFAULT 0,
        outcome_cold INTEGER NOT NULL DEFAULT 0,
        effectiveness_score REAL NOT NULL DEFAULT 0.5,
        last_injected_at REAL NOT NULL DEFAULT 0.0,
        provider_id TEXT NOT NULL DEFAULT '',
        model_name TEXT NOT NULL DEFAULT '',
        persona_prompt_hash TEXT NOT NULL DEFAULT '',
        system_prompt_hash TEXT NOT NULL DEFAULT '',
        user_prompt TEXT NOT NULL DEFAULT '',
        history_messages_json TEXT NOT NULL DEFAULT '[]',
        distilled INTEGER NOT NULL DEFAULT 0,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_uf_umo_window ON utterance_feedback(umo, window_status, replied_at)",
    "CREATE INDEX IF NOT EXISTS idx_uf_umo_persona_verdict ON utterance_feedback(umo, persona_id, verdict, status)",
    "CREATE INDEX IF NOT EXISTS idx_uf_persona_distilled ON utterance_feedback(persona_id, distilled, window_status)",
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS utterance_feedback_fts
    USING fts5(content, feedback_id UNINDEXED, tokenize='unicode61')
    """,
    """
    CREATE TABLE IF NOT EXISTS expression_lessons (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        scope_type TEXT NOT NULL DEFAULT 'group',
        umo TEXT NOT NULL DEFAULT '',
        persona_id TEXT NOT NULL DEFAULT '',
        member_id TEXT NOT NULL DEFAULT '',
        lesson_key TEXT NOT NULL,
        kind TEXT NOT NULL DEFAULT 'do',
        situation TEXT NOT NULL DEFAULT '',
        guidance TEXT NOT NULL DEFAULT '',
        examples_json TEXT NOT NULL DEFAULT '[]',
        source_feedback_ids_json TEXT NOT NULL DEFAULT '[]',
        confidence REAL NOT NULL DEFAULT 0.7,
        revision INTEGER NOT NULL DEFAULT 1,
        status TEXT NOT NULL DEFAULT 'active',
        outcome_archived INTEGER NOT NULL DEFAULT 0,
        hit_count INTEGER NOT NULL DEFAULT 0,
        outcome_pos INTEGER NOT NULL DEFAULT 0,
        outcome_neu INTEGER NOT NULL DEFAULT 0,
        outcome_neg INTEGER NOT NULL DEFAULT 0,
        outcome_cold INTEGER NOT NULL DEFAULT 0,
        effectiveness_score REAL NOT NULL DEFAULT 0.5,
        last_injected_at REAL NOT NULL DEFAULT 0.0,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        UNIQUE(scope_type, umo, persona_id, member_id, lesson_key)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_lessons_scope_status ON expression_lessons(scope_type, umo, persona_id, status)",
    """
    CREATE TABLE IF NOT EXISTS expression_lesson_revisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        lesson_id INTEGER NOT NULL,
        revision INTEGER NOT NULL,
        scope_type TEXT NOT NULL DEFAULT 'group',
        umo TEXT NOT NULL DEFAULT '',
        persona_id TEXT,
        member_id TEXT,
        kind TEXT NOT NULL DEFAULT 'do',
        situation TEXT NOT NULL DEFAULT '',
        guidance TEXT NOT NULL DEFAULT '',
        examples_json TEXT NOT NULL DEFAULT '[]',
        source_feedback_ids_json TEXT NOT NULL DEFAULT '[]',
        confidence REAL NOT NULL DEFAULT 0.7,
        reason TEXT NOT NULL DEFAULT '',
        actor TEXT NOT NULL DEFAULT '',
        created_at REAL NOT NULL,
        FOREIGN KEY(lesson_id) REFERENCES expression_lessons(id) ON DELETE CASCADE
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_lesson_rev_lesson ON expression_lesson_revisions(lesson_id, revision DESC)",
    """
    CREATE TABLE IF NOT EXISTS feedback_platform_msgs (
        umo TEXT NOT NULL,
        platform_msg_id TEXT NOT NULL,
        feedback_id INTEGER NOT NULL,
        created_at REAL NOT NULL,
        PRIMARY KEY(umo, platform_msg_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_feedback_pmsg_fid ON feedback_platform_msgs(feedback_id)",
    # 8. Short-Lived Bot Reply <-> Injected Memory Links (TTL 14d, for Quoted-Reply Self-Correction)
    """
    CREATE TABLE IF NOT EXISTS bot_reply_memory_links (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        umo TEXT NOT NULL,
        persona_id TEXT NOT NULL DEFAULT '',
        bot_msg_id TEXT NOT NULL DEFAULT '',
        platform_msg_ids_json TEXT NOT NULL DEFAULT '[]',
        injected_memory_ids_json TEXT NOT NULL DEFAULT '[]',
        reply_text TEXT NOT NULL DEFAULT '',
        target_member_id TEXT NOT NULL DEFAULT '',
        target_member_name TEXT NOT NULL DEFAULT '',
        created_at REAL NOT NULL,
        expires_at REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_brml_umo_created ON bot_reply_memory_links(umo, created_at DESC)",
    "CREATE INDEX IF NOT EXISTS idx_brml_expires ON bot_reply_memory_links(expires_at)",
    """
    CREATE TABLE IF NOT EXISTS bot_reply_link_msg_ids (
        umo TEXT NOT NULL,
        msg_id TEXT NOT NULL,
        link_id INTEGER NOT NULL,
        expires_at REAL NOT NULL,
        PRIMARY KEY(umo, msg_id)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_brml_msg_expires ON bot_reply_link_msg_ids(expires_at)",
    # 9. Lightweight Natural Follow-Up Queue (Deduped, TTL 12-72h)
    """
    CREATE TABLE IF NOT EXISTS followup_cues (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        umo TEXT NOT NULL,
        persona_id TEXT NOT NULL DEFAULT '',
        member_id TEXT NOT NULL,
        member_name TEXT NOT NULL DEFAULT '',
        is_private INTEGER NOT NULL DEFAULT 0,
        cue_key TEXT NOT NULL,
        category TEXT NOT NULL DEFAULT 'event',
        summary TEXT NOT NULL,
        source_evidence_ids_json TEXT NOT NULL DEFAULT '[]',
        due_at REAL NOT NULL,
        expires_at REAL NOT NULL,
        status TEXT NOT NULL DEFAULT 'pending',
        injected_at REAL NOT NULL DEFAULT 0.0,
        consumed_at REAL NOT NULL DEFAULT 0.0,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        UNIQUE(umo, member_id, cue_key)
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_followup_cues_lookup ON followup_cues(umo, member_id, status, expires_at)",
    "CREATE INDEX IF NOT EXISTS idx_followup_cues_private_due ON followup_cues(is_private, status, due_at, expires_at)",
)


def apply_unified_schema(conn: sqlite3.Connection) -> None:
    """Apply all idempotent DDL statements for the unified Memory/Learning/Chronicle DB."""
    for stmt in SCHEMA_STATEMENTS:
        conn.execute(stmt)
    for stmt in PERSONA_GROWTH_SCHEMA_STATEMENTS:
        conn.execute(stmt)
    for table in ("persona_stances", "persona_reflections"):
        cols = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        if "scope_umo" not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN scope_umo TEXT NOT NULL DEFAULT ''")
        if "autonomous" not in cols:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN autonomous INTEGER NOT NULL DEFAULT 0")
    uf_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(utterance_feedback)").fetchall()}
    for col_name, col_ddl in (
        ("platform_msg_ids_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("emoji_reactions_json", "TEXT NOT NULL DEFAULT '[]'"),
        ("emoji_reaction_bonus", "REAL NOT NULL DEFAULT 0.0"),
    ):
        if col_name not in uf_cols:
            conn.execute(f"ALTER TABLE utterance_feedback ADD COLUMN {col_name} {col_ddl}")


PERSONA_GROWTH_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS persona_stances (
        stance_id TEXT PRIMARY KEY,
        persona_id TEXT NOT NULL,
        topic TEXT NOT NULL,
        position TEXT NOT NULL,
        confidence REAL NOT NULL DEFAULT 0.6,
        status TEXT NOT NULL DEFAULT 'active',
        evidence_refs_json TEXT NOT NULL DEFAULT '[]',
        revision INTEGER NOT NULL DEFAULT 1,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_persona_stances ON persona_stances(persona_id, status, updated_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS persona_stance_revisions (
        revision_id TEXT PRIMARY KEY,
        stance_id TEXT NOT NULL,
        persona_id TEXT NOT NULL,
        topic TEXT NOT NULL,
        position TEXT NOT NULL,
        confidence REAL NOT NULL,
        evidence_refs_json TEXT NOT NULL DEFAULT '[]',
        reason TEXT NOT NULL DEFAULT '',
        created_at REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_persona_stance_revisions ON persona_stance_revisions(stance_id, created_at DESC)",
    """
    CREATE TABLE IF NOT EXISTS persona_reflections (
        reflection_id TEXT PRIMARY KEY,
        persona_id TEXT NOT NULL,
        summary TEXT NOT NULL,
        evidence_refs_json TEXT NOT NULL DEFAULT '[]',
        created_at REAL NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_persona_reflections ON persona_reflections(persona_id, created_at DESC)",
)

# Keep the expression identical in the index and both candidate lookup queries.
CONFLICT_FILTER = "domain='memory' AND kind='memory_conflict' AND status='pending'"
NEW_MEMORY_ID = "CAST(CASE WHEN json_valid(payload_json) THEN json_extract(payload_json,'$.new_memory_id') END AS INTEGER)"


def apply_memory_extensions(conn: sqlite3.Connection) -> None:
    """Additive migration, also for existing v8 databases. Keep all historic cue IDs and keys."""
    from . import feedback_revisions, privacy_state, raw_sources, source_checks
    from .cue_sources import install_cue_sources
    from .feedback_store import install_feedback_indexes
    from .quote_links import install

    install(conn)
    privacy_state.install(conn)
    raw_sources.install(conn)
    # Record the legacy boundary once. A missing digest on a new event is not a legacy source.
    conn.execute("""INSERT OR IGNORE INTO _sdk_schema_meta(key,value)
        SELECT 'legacy_chronicle_max_id',coalesce(min(id)-1,(SELECT max(id) FROM chronicle_events),0)
        FROM chronicle_events WHERE source_digest IS NOT NULL""")

    conn.create_function("memory_fold", 1, lambda text: str(text or "").strip().casefold(), deterministic=True)
    feedback_revisions.install(conn)
    if "outcome_archived" not in {r[1] for r in conn.execute("PRAGMA table_info(expression_lessons)")}:
        conn.execute("ALTER TABLE expression_lessons ADD COLUMN outcome_archived INTEGER NOT NULL DEFAULT 0")
    install_feedback_indexes(conn)
    # Older databases can contain duplicate deliveries. Preserve all existing
    # evidence IDs and check under the same write lock as the new event.
    conn.execute("CREATE INDEX IF NOT EXISTS idx_evidence_delivery ON evidence("
                 "umo, persona_id, sender_id, message_id) WHERE role='user' AND message_id<>''")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_feedback_bot_msg ON utterance_feedback(umo, bot_msg_id, id)")
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_conflict_old ON review_queue(target_id, umo) WHERE {CONFLICT_FILTER}")
    conn.execute(f"CREATE INDEX IF NOT EXISTS idx_conflict_new ON review_queue({NEW_MEMORY_ID}, umo) WHERE {CONFLICT_FILTER}")
    if "stored_at" not in {r[1] for r in conn.execute("PRAGMA table_info(memories)")}:
        conn.execute("ALTER TABLE memories ADD COLUMN stored_at REAL NOT NULL DEFAULT 0")
    if "embedding_space" not in {r[1] for r in conn.execute("PRAGMA table_info(memories)")}:
        # NULL means the provider is unknown. Do not relabel or rebuild old vectors.
        conn.execute("ALTER TABLE memories ADD COLUMN embedding_space TEXT")
    # Reads and reinforcement must not invalidate a pending review.
    if "review_revision" not in {r[1] for r in conn.execute("PRAGMA table_info(memories)")}:
        conn.execute("ALTER TABLE memories ADD COLUMN review_revision INTEGER NOT NULL DEFAULT 0")
    conn.execute("""
        CREATE TRIGGER IF NOT EXISTS memory_review_revision
        AFTER UPDATE OF content, atom_type, entities_json, evidence_ids_json, umo, persona_id, metadata_json,
                        status, superseded_by, importance, confidence, created_at, ttl_days, decay_type ON memories
        BEGIN
            UPDATE memories SET review_revision = OLD.review_revision + 1 WHERE id = NEW.id;
        END
    """)
    install_cue_sources(conn)
    source_checks.install(conn)
    conn.execute("""CREATE TABLE IF NOT EXISTS memory_delivery_keys(
        umo TEXT NOT NULL, receipt TEXT NOT NULL, PRIMARY KEY(umo, receipt)) WITHOUT ROWID""")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_review_persona_page "
                 "ON review_queue(domain, persona_id, status, created_at DESC, id DESC)")
    # Existing tables have UNIQUE(umo, member_id, cue_key). Use a distinct physical
    # key per occurrence and a stable logical key for pending-only uniqueness.
    if "series_key" not in {r[1] for r in conn.execute("PRAGMA table_info(followup_cues)")}:
        conn.execute("ALTER TABLE followup_cues ADD COLUMN series_key TEXT")
    conn.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS idx_followup_active_series ON followup_cues(
            umo, member_id, persona_id, COALESCE(series_key, cue_key)
        ) WHERE status='pending'
    """)
    conn.execute("CREATE INDEX IF NOT EXISTS idx_followup_history ON followup_cues("
                 "umo, member_id, persona_id, COALESCE(series_key, cue_key))")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_followup_expiry ON followup_cues(expires_at) WHERE status='pending'")
