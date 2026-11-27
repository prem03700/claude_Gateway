import { readFileSync } from "node:fs";
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import {
  CallToolRequestSchema,
  ListToolsRequestSchema
} from "@modelcontextprotocol/sdk/types.js";

const envPath = new URL("./.env", import.meta.url);

for (const line of readFileSync(envPath, "utf8").split(/\r?\n/)) {
  const match = line.match(
    /^\s*(NVIDIA_API_KEY|NEMOTRON_MODEL)\s*=\s*(.*?)\s*$/
  );

  if (match) {
    process.env[match[1]] = match[2].replace(/^["']|["']$/g, "");
  }
}

const apiKey = process.env.NVIDIA_API_KEY;
const model = process.env.NEMOTRON_MODEL;

if (!apiKey || !model) {
  throw new Error("Missing NVIDIA API configuration");
}

const API_URL = "https://integrate.api.nvidia.com/v1/chat/completions";
const MAX_TOKENS_PER_REQUEST = 4096;
const MAX_CONTINUATIONS = 3;

const server = new Server(
  { name: "nemotron", version: "1.1.0" },
  { capabilities: { tools: {} } }
);

server.setRequestHandler(ListToolsRequestSchema, async () => ({
  tools: [
    {
      name: "ask_nemotron",
      description:
        "Ask NVIDIA-hosted Nemotron a question. Supports longer answers, " +
        "automatic continuation after output-token limits, and API diagnostics.",
      inputSchema: {
        type: "object",
        properties: {
          prompt: {
            type: "string",
            description: "The question or instruction for Nemotron."
          }
        },
        required: ["prompt"]
      }
    }
  ]
}));

async function requestCompletion(messages) {
  const response = await fetch(API_URL, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${apiKey}`,
      "Content-Type": "application/json"
    },
    body: JSON.stringify({
      model,
      messages,
      max_tokens: MAX_TOKENS_PER_REQUEST
    }),
    signal: AbortSignal.timeout(120000)
  });

  if (!response.ok) {
    const details = (await response.text()).slice(0, 1000);
    throw new Error(`NVIDIA API error ${response.status}: ${details}`);
  }

  return response.json();
}

server.setRequestHandler(CallToolRequestSchema, async (request) => {
  if (request.params.name !== "ask_nemotron") {
    throw new Error("Unknown tool");
  }

  const prompt = request.params.arguments?.prompt;

  if (typeof prompt !== "string" || !prompt.trim()) {
    throw new Error("Prompt must not be empty");
  }

  const messages = [{ role: "user", content: prompt.trim() }];
  const parts = [];
  const finishReasons = [];
  let totalCompletionTokens = 0;
  let totalPromptTokens = 0;
  let usageAvailable = false;
  let continuationCount = 0;
  let finalFinishReason = "unknown";

  try {
    for (let attempt = 0; attempt <= MAX_CONTINUATIONS; attempt++) {
      const data = await requestCompletion(messages);
      const choice = data.choices?.[0];

      if (!choice) {
        throw new Error("NVIDIA API returned no completion choice");
      }

      const content = choice.message?.content ?? "";
      const finishReason = choice.finish_reason ?? "unknown";

      parts.push(content);
      finishReasons.push(finishReason);
      finalFinishReason = finishReason;

      if (data.usage) {
        usageAvailable = true;
        totalCompletionTokens += data.usage.completion_tokens ?? 0;
        totalPromptTokens += data.usage.prompt_tokens ?? 0;
      }

      // Continue only when the API explicitly reports token-limit termination.
      if (finishReason !== "length" || attempt === MAX_CONTINUATIONS) {
        break;
      }

      continuationCount++;

      messages.push(
        { role: "assistant", content },
        {
          role: "user",
          content:
            "Continue your previous answer from exactly where it stopped. " +
            "Do not repeat completed sections. Finish the explanation fully, " +
            "including any unfinished sentence, formula, code, or list."
        }
      );
    }

    const answer = parts.join("\n");

    const diagnostics = [
      "",
      "--- Nemotron API diagnostics ---",
      `Model: ${model}`,
      `Final finish_reason: ${finalFinishReason}`,
      `Finish reasons: ${finishReasons.join(", ")}`,
      `Continuation requests: ${continuationCount}`,
      `Output-token limit per request: ${MAX_TOKENS_PER_REQUEST}`,
      usageAvailable
        ? `Total completion tokens: ${totalCompletionTokens}`
        : "Completion-token usage: not provided by API",
      usageAvailable
        ? `Total prompt tokens: ${totalPromptTokens}`
        : "Prompt-token usage: not provided by API",
      finalFinishReason === "length"
        ? "Warning: The answer may still be incomplete; the continuation limit was reached."
        : "Check finish_reason and the answer ending to assess completion."
    ];

    return {
      content: [
        {
          type: "text",
          text: `${answer}\n\n${diagnostics.join("\n")}`
        }
      ]
    };
  } catch (error) {
    return {
      isError: true,
      content: [
        {
          type: "text",
          text: `Nemotron request failed: ${error.message}`
        }
      ]
    };
  }
});

await server.connect(new StdioServerTransport());
