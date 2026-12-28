-- Supabase pgvector schema for Purusharth-Studio-Analyzer
-- Run each block in Supabase SQL Editor in order.

-- 1. Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- 2. Track indexed photos from any storage provider (R2, local NAS, etc.)
CREATE TABLE IF NOT EXISTS indexed_images (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    image_key TEXT UNIQUE NOT NULL,
    collection_scope TEXT NOT NULL DEFAULT 'default',
    etag TEXT,
    size_bytes BIGINT DEFAULT 0,
    status TEXT NOT NULL, -- 'indexed', 'failed', 'no_faces'
    face_count INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_img_collection ON indexed_images(collection_scope);

-- 3. Store 512-dim InsightFace embeddings per detected face
CREATE TABLE IF NOT EXISTS face_embeddings (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    image_key TEXT NOT NULL REFERENCES indexed_images(image_key) ON DELETE CASCADE,
    collection_scope TEXT NOT NULL DEFAULT 'default',
    face_index INTEGER NOT NULL,
    embedding vector(512) NOT NULL,
    model_version TEXT NOT NULL,
    bounding_box JSONB,
    confidence REAL NOT NULL DEFAULT 1.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_face_collection ON face_embeddings(collection_scope);
CREATE INDEX IF NOT EXISTS idx_face_image_key ON face_embeddings(image_key);

-- 4. HNSW index for fast cosine similarity search
CREATE INDEX IF NOT EXISTS idx_face_embedding_hnsw
    ON face_embeddings
    USING hnsw (embedding vector_cosine_ops);

-- 5. Persistent batch indexing job state (replaces in-memory jobs_db)
CREATE TABLE IF NOT EXISTS batch_jobs (
    job_id TEXT PRIMARY KEY,
    status TEXT NOT NULL, -- 'pending', 'in_progress', 'completed', 'failed'
    collection_scope TEXT NOT NULL DEFAULT 'default',
    total_items INTEGER NOT NULL DEFAULT 0,
    processed_items INTEGER NOT NULL DEFAULT 0,
    successful_items INTEGER NOT NULL DEFAULT 0,
    failed_items INTEGER NOT NULL DEFAULT 0,
    errors JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- 6. Persistent RAM / process telemetry for crash & OOM debugging
CREATE TABLE IF NOT EXISTS memory_telemetry (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    stage TEXT NOT NULL,
    rss_mb REAL NOT NULL,
    peak_rss_mb REAL NOT NULL,
    object_key TEXT,
    job_id TEXT,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_telemetry_created ON memory_telemetry(created_at DESC);

