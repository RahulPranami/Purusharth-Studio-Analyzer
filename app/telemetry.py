"""Process memory telemetry with persistent store logging for OOM debugging."""

import logging
import os
from typing import Any, Dict, Optional

logger = logging.getLogger("purusharth_telemetry")


def get_memory_mb() -> Dict[str, float]:
    """
    Read current and peak process RSS memory in megabytes.
    Uses /proc/self/status on Linux containers (Render) and falls back gracefully elsewhere.
    """
    rss_mb = 0.0
    peak_rss_mb = 0.0

    proc_status = "/proc/self/status"
    if os.path.exists(proc_status):
        try:
            with open(proc_status, "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        rss_mb = int(line.split()[1]) / 1024.0
                    elif line.startswith("VmHWM:"):
                        peak_rss_mb = int(line.split()[1]) / 1024.0
            return {
                "rss_mb": round(rss_mb, 2),
                "peak_rss_mb": round(max(peak_rss_mb, rss_mb), 2),
            }
        except Exception:
            pass

    # Fallback for non-Linux dev environments
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF)
        rss_mb = usage.ru_maxrss / 1024.0
        return {"rss_mb": round(rss_mb, 2), "peak_rss_mb": round(rss_mb, 2)}
    except Exception:
        return {"rss_mb": 0.0, "peak_rss_mb": 0.0}


def record_telemetry(
    store: Any,
    stage: str,
    object_key: Optional[str] = None,
    job_id: Optional[str] = None,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, float]:
    """Log current/peak RSS and persist a checkpoint to the active IndexStore."""
    mem = get_memory_mb()
    logger.info(
        "[MEM] stage=%s rss=%.1fMB peak=%.1fMB key=%s job=%s",
        stage,
        mem["rss_mb"],
        mem["peak_rss_mb"],
        object_key or "-",
        job_id or "-",
    )
    if store is not None and hasattr(store, "record_telemetry"):
        try:
            store.record_telemetry(
                stage=stage,
                rss_mb=mem["rss_mb"],
                peak_rss_mb=mem["peak_rss_mb"],
                object_key=object_key,
                job_id=job_id,
                details=details or {},
            )
        except Exception as err:
            logger.debug("Telemetry persistence skipped: %s", err)
    return mem
