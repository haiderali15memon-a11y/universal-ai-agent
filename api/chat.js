const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function callGemini({ apiKey, model, prompt, mode }) {
  const response = await fetch(
    "https://generativelanguage.googleapis.com/v1beta/interactions",
    {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "x-goog-api-key": apiKey
      },
      body: JSON.stringify({
        model,
        input: prompt,
        system_instruction: `You are an AI agent in mode: ${mode}. Reply clearly and helpfully.`
      })
    }
  );

  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(
      data.error?.message || data.message || `Gemini API returned HTTP ${response.status}`
    );
    error.status = response.status;
    throw error;
  }

  const reply =
    data.output_text ||
    (data.steps || [])
      .filter((step) => step.type === "model_output")
      .flatMap((step) => step.content || [])
      .filter((part) => part.type === "text" && part.text)
      .map((part) => part.text)
      .join("\n") ||
    "";

  if (!reply.trim()) throw new Error("Gemini returned an empty response");
  return reply;
}

function isTemporaryFailure(error) {
  const message = String(error.message || "").toLowerCase();
  return [429, 500, 502, 503, 504].includes(error.status) ||
    message.includes("high demand") ||
    message.includes("temporarily unavailable") ||
    message.includes("overloaded") ||
    message.includes("try again later");
}

export default async function handler(req, res) {
  if (req.method !== "POST") {
    return res.status(405).json({ error: "Only POST requests allowed" });
  }

  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    return res.status(500).json({ error: "GEMINI_API_KEY missing in Vercel" });
  }

  const { prompt, mode = "All-Purpose Assistant", model = "gemini-3.8-flash" } = req.body || {};
  if (!prompt || typeof prompt !== "string") {
    return res.status(400).json({ error: "Prompt is required" });
  }

  const primaryModel = model || "gemini-3.8-flash";
  const fallbackModel = "gemini-3.5-flash-lite";

  try {
    let reply;
    try {
      reply = await callGemini({ apiKey, model: primaryModel, prompt, mode });
    } catch (firstError) {
      if (!isTemporaryFailure(firstError)) throw firstError;

      // Briefly retry the selected model once before switching to the lighter fallback.
      await sleep(800);
      try {
        reply = await callGemini({ apiKey, model: primaryModel, prompt, mode });
      } catch (retryError) {
        if (!isTemporaryFailure(retryError) || primaryModel === fallbackModel) {
          throw retryError;
        }
        reply = await callGemini({ apiKey, model: fallbackModel, prompt, mode });
      }
    }

    return res.status(200).json({ reply });
  } catch (err) {
    return res.status(err.status && err.status >= 400 && err.status < 500 ? err.status : 503).json({
      error: err.message || "AI service is temporarily unavailable. Please try again."
    });
  }
}
