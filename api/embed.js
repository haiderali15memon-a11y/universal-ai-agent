import { timingSafeEqual } from "node:crypto";

const EMBEDDING_URL =
  "https://generativelanguage.googleapis.com/v1beta/models/gemini-embedding-2:embedContent";
const EMBEDDING_DIMENSIONS = 768;
const MAX_TEXT_LENGTH = 24000;
const REQUEST_TIMEOUT_MS = 20000;

function isAuthorized(req) {
  const expected = process.env.RAG_INGEST_SECRET;
  const header = req.headers.authorization || "";
  if (!expected || !header.startsWith("Bearer ")) return false;
  const supplied = Buffer.from(header.slice(7));
  const expectedBytes = Buffer.from(expected);
  return supplied.length === expectedBytes.length &&
    timingSafeEqual(supplied, expectedBytes);
}

export default async function handler(req, res) {
  if (req.method !== "POST") {
    res.setHeader("Allow", "POST");
    return res.status(405).json({ error: "Only POST requests allowed" });
  }

  if (!isAuthorized(req)) {
    return res.status(401).json({ error: "Unauthorized embedding request." });
  }

  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return res.status(500).json({
      error: "GEMINI_API_KEY missing in Vercel Environment Variables.",
    });
  }

  const { text } = req.body || {};
  if (typeof text !== "string" || !text.trim()) {
    return res.status(400).json({ error: "A non-empty text field is required." });
  }

  const cleanText = text.trim();
  if (cleanText.length > MAX_TEXT_LENGTH) {
    return res.status(413).json({
      error: `Text is too long. Maximum length is ${MAX_TEXT_LENGTH} characters.`,
    });
  }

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
        content: { parts: [{ text: cleanText }] },
        output_dimensionality: EMBEDDING_DIMENSIONS,
      }),
      signal: controller.signal,
    });

    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const message =
        data?.error?.message || `Gemini embedding request failed (${response.status}).`;
      return res.status(response.status >= 400 && response.status < 500 ? response.status : 502)
        .json({ error: message });
    }

    const values = data?.embedding?.values;
    if (!Array.isArray(values) || values.length !== EMBEDDING_DIMENSIONS ||
        !values.every((value) => Number.isFinite(value))) {
      return res.status(502).json({
        error: "Gemini returned an invalid embedding vector.",
      });
    }

    return res.status(200).json({
      dimensions: values.length,
      embedding: values,
    });
  } catch (error) {
    const timedOut = error?.name === "AbortError";
    return res.status(timedOut ? 504 : 502).json({
      error: timedOut ? "Gemini embedding request timed out." : "Gemini embedding service is unavailable.",
    });
  } finally {
    clearTimeout(timeout);
  }
}
