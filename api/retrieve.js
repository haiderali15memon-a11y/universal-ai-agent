import { neon } from "@neondatabase/serverless";
import { timingSafeEqual } from "node:crypto";

const EMBEDDING_URL =
  "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent";
const DIMENSIONS = 768;
const MAX_QUERY_LENGTH = 2000;
const REQUEST_TIMEOUT_MS = 18000;

function isAuthorized(req) {
  const expected = process.env.RAG_INGEST_SECRET;
  const header = req.headers.authorization || "";
  if (!expected || !header.startsWith("Bearer ")) return false;

  const supplied = Buffer.from(header.slice(7));
  const expectedBytes = Buffer.from(expected);
  return supplied.length === expectedBytes.length &&
    timingSafeEqual(supplied, expectedBytes);
}

async function createEmbedding(query, apiKey) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

  try {
    const response = await fetch(EMBEDDING_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": apiKey,
      },
      body: JSON.stringify({
        content: { parts: [{ text: query }] },
        embedContentConfig: {
          outputDimensionality: DIMENSIONS,
          taskType: "RETRIEVAL_QUERY",
        },
      }),
      signal: controller.signal,
    });

    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data?.error?.message || `Embedding API returned ${response.status}.`);
    }

    const values = data?.embedding?.values;
    if (!Array.isArray(values) || values.length !== DIMENSIONS ||
        !values.every(Number.isFinite)) {
      throw new Error("Embedding API returned an invalid vector.");
    }
    return values;
  } finally {
    clearTimeout(timeout);
  }
}

export default async function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return res.status(405).json({ error: "Only POST requests allowed." });
  }

  if (!isAuthorized(req)) {
    return res.status(401).json({ error: "Unauthorized retrieval request." });
  }

  const apiKey = process.env.GEMINI_API_KEY;
  const databaseUrl = process.env.DATABASE_URL;
  if (!apiKey || !databaseUrl) {
    return res.status(503).json({ error: "RAG service is not configured." });
  }

  const body = req.body || {};
  const query = typeof body.query === "string" ? body.query.trim() : "";
  const limit = Number.isInteger(body.limit) ? Math.min(8, Math.max(1, body.limit)) : 5;
  const documentId = body.documentId == null ? null : String(body.documentId);

  if (!query) {
    return res.status(400).json({ error: "A non-empty query is required." });
  }
  if (query.length > MAX_QUERY_LENGTH) {
    return res.status(413).json({ error: `Query is too long. Maximum length is ${MAX_QUERY_LENGTH} characters.` });
  }
  if (documentId && !/^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(documentId)) {
    return res.status(400).json({ error: "documentId must be a valid UUID." });
  }

  try {
    const embedding = await createEmbedding(query, apiKey);
    const sql = neon(databaseUrl);
    const rows = await sql`
      SELECT chunk_id, document_id, content, metadata, similarity
      FROM public.match_document_chunks(
        ${JSON.stringify(embedding)}::vector,
        ${limit}::integer,
        ${documentId}::uuid
      )
    `;

    return res.status(200).json({
      ok: true,
      count: rows.length,
      dimensions: DIMENSIONS,
      results: rows.map((row) => ({
        chunkId: row.chunk_id,
        documentId: row.document_id,
        content: row.content,
        metadata: row.metadata,
        similarity: Number(row.similarity),
      })),
    });
  } catch (error) {
    console.error("RAG retrieval failed:", error?.message || "Unknown error");
    return res.status(502).json({ error: "Knowledge lookup failed. Check server logs and try again." });
  }
}
