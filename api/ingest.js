import { neon } from "@neondatabase/serverless";
import { timingSafeEqual } from "node:crypto";

const EMBEDDING_URL =
  "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent";
const DIMENSIONS = 768;
const MAX_CONTENT_LENGTH = 10000;
const CHUNK_SIZE = 1100;
const CHUNK_OVERLAP = 120;
const EMBEDDING_CONCURRENCY = 4;

function isAuthorized(req) {
  const expected = process.env.RAG_INGEST_SECRET;
  const header = req.headers.authorization || "";
  if (!expected || !header.startsWith("Bearer ")) return false;

  const supplied = Buffer.from(header.slice(7));
  const expectedBytes = Buffer.from(expected);
  return supplied.length === expectedBytes.length &&
    timingSafeEqual(supplied, expectedBytes);
}

function splitIntoChunks(input) {
  const chunks = [];
  let start = 0;

  while (start < input.length) {
    let end = Math.min(start + CHUNK_SIZE, input.length);
    if (end < input.length) {
      const boundary = input.lastIndexOf(" ", end);
      if (boundary > start + Math.floor(CHUNK_SIZE * 0.65)) end = boundary;
    }

    const chunk = input.slice(start, end).trim();
    if (chunk) chunks.push(chunk);
    if (end >= input.length) break;
    start = Math.max(end - CHUNK_OVERLAP, start + 1);
  }

  return chunks;
}

async function createEmbedding(text, apiKey, title) {
  const controller = new AbortController();
  const timeout = setTimeout(() => controller.abort(), 18000);

  try {
    const response = await fetch(EMBEDDING_URL, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": apiKey,
      },
      body: JSON.stringify({
        content: { parts: [{ text }] },
        embedContentConfig: {
          outputDimensionality: DIMENSIONS,
          taskType: "RETRIEVAL_DOCUMENT",
          title: title || "Untitled document",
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

async function mapWithConcurrency(items, limit, mapper) {
  const results = new Array(items.length);
  let nextIndex = 0;

  async function worker() {
    while (true) {
      const index = nextIndex++;
      if (index >= items.length) return;
      results[index] = await mapper(items[index], index);
    }
  }

  await Promise.all(
    Array.from({ length: Math.min(limit, items.length) }, () => worker())
  );
  return results;
}

export default async function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return res.status(405).json({ error: "Only POST requests allowed." });
  }

  if (!isAuthorized(req)) {
    return res.status(401).json({ error: "Unauthorized ingestion request." });
  }

  const apiKey = process.env.GEMINI_API_KEY;
  const databaseUrl = process.env.DATABASE_URL;
  if (!apiKey || !databaseUrl) {
    return res.status(503).json({
      error: "RAG service is not configured. Check server environment variables.",
    });
  }

  const body = req.body || {};
  const title = typeof body.title === "string" ? body.title.trim().slice(0, 200) : "";
  const source = typeof body.source === "string" ? body.source.trim().slice(0, 500) : "";
  const content = typeof body.content === "string" ? body.content.trim() : "";
  const metadata = body.metadata && typeof body.metadata === "object" &&
    !Array.isArray(body.metadata) ? body.metadata : {};

  if (!content) {
    return res.status(400).json({ error: "Document content is required." });
  }
  if (content.length > MAX_CONTENT_LENGTH) {
    return res.status(413).json({
      error: `Document is too long. Maximum length is ${MAX_CONTENT_LENGTH} characters per request.`,
    });
  }

  const chunks = splitIntoChunks(content);
  if (!chunks.length) {
    return res.status(400).json({ error: "Document contains no usable text." });
  }

  const sql = neon(databaseUrl);
  let documentId;

  try {
    const inserted = await sql`
      INSERT INTO public.documents (title, source, metadata)
      VALUES (
        ${title || "Untitled document"},
        ${source || null},
        ${JSON.stringify(metadata)}::jsonb
      )
      RETURNING id
    `;
    documentId = inserted[0]?.id;
    if (!documentId) throw new Error("Could not create document record.");

    const embeddings = await mapWithConcurrency(
      chunks,
      EMBEDDING_CONCURRENCY,
      (chunk) => createEmbedding(chunk, apiKey, title || "Untitled document")
    );

    for (let index = 0; index < chunks.length; index++) {
      await sql`
        INSERT INTO public.document_chunks
          (document_id, chunk_index, content, embedding, metadata)
        VALUES (
          ${documentId},
          ${index},
          ${chunks[index]},
          ${JSON.stringify(embeddings[index])}::vector,
          ${JSON.stringify({ title: title || "Untitled document", source })}::jsonb
        )
      `;
    }

    return res.status(201).json({
      ok: true,
      documentId,
      chunksCreated: chunks.length,
      dimensions: DIMENSIONS,
    });
  } catch (error) {
    if (documentId) {
      try {
        await sql`DELETE FROM public.documents WHERE id = ${documentId}`;
      } catch {
        // Keep the original failure; the foreign key cascade normally removes chunks.
      }
    }
    console.error("RAG ingestion failed:", error?.message || "Unknown error");
    return res.status(502).json({
      error: "Document ingestion failed. Check the server logs and try again.",
    });
  }
}
