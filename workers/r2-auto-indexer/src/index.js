/**
 * $0/month Cloudflare Worker (Free Tier) for auto-indexing R2 photos.
 *
 * 1. Cron Trigger (every 10 min): Calls POST /index/r2-batch on Render to index new photos
 *    (Render skips already-indexed photos via ETag, and this also keeps Render awake).
 * 2. Optional HTTP POST /notify: Mobile app can POST {"object_key": "...", "collection_scope": "..."}
 *    and get an immediate 202 response while the Worker triggers Render in the background.
 */

export default {
  // Runs automatically on Cloudflare Free Cron schedule
  async scheduled(_event, env, ctx) {
    const baseUrl = env.ANALYZER_API_URL.replace(/\/+$/, "");
    const headers = { "Content-Type": "application/json" };
    if (env.ANALYZER_API_KEY) {
      headers["X-API-Key"] = env.ANALYZER_API_KEY;
    }

    ctx.waitUntil(
      fetch(`${baseUrl}/index/r2-batch`, {
        method: "POST",
        headers,
        body: JSON.stringify({
          prefix: env.DEFAULT_PREFIX || "",
          collection_scope: env.DEFAULT_SCOPE || "default",
          force_reindex: false,
          max_items: 25,
        }),
      }).catch((err) => console.error("Scheduled batch trigger failed:", err))
    );
  },

  // Optional instant webhook for your mobile app (returns 202 immediately)
  async fetch(request, env, ctx) {
    if (request.method !== "POST") {
      return new Response("Method Not Allowed", { status: 405 });
    }

    let body;
    try {
      body = await request.json();
    } catch {
      return new Response("Invalid JSON", { status: 400 });
    }

    if (!body?.object_key) {
      return new Response("Missing object_key", { status: 400 });
    }

    const baseUrl = env.ANALYZER_API_URL.replace(/\/+$/, "");
    const headers = { "Content-Type": "application/json" };
    if (env.ANALYZER_API_KEY) {
      headers["X-API-Key"] = env.ANALYZER_API_KEY;
    }

    ctx.waitUntil(
      fetch(`${baseUrl}/index/r2-object`, {
        method: "POST",
        headers,
        body: JSON.stringify({
          object_key: body.object_key,
          collection_scope: body.collection_scope || env.DEFAULT_SCOPE || "default",
          force_reindex: false,
        }),
      }).catch((err) => console.error("Instant index trigger failed:", err))
    );

    return Response.json({ status: "accepted", object_key: body.object_key }, { status: 202 });
  },
};
