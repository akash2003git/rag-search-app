import { NextResponse } from "next/server";
import { createClient } from "@supabase/supabase-js";
import { GoogleGenAI } from "@google/genai";

interface Result {
  id: number;
  content: string;
  similarity: number;
}

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY!,
})

const supabase = createClient(
  process.env.NEXT_PUBLIC_SUPABASE_URL!,
  process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_DEFAULT_KEY!
);

export async function POST(req: Request) {
  try {
    const { query } = await req.json();

    if (!query) {
      return NextResponse.json({ error: "No query provided" }, { status: 400 });
    }

    const res = await ai.models.embedContent({
      model: "gemini-embedding-001",
      contents: query,
      config: { outputDimensionality: 768, taskType: 'RETRIEVAL_QUERY' },
    });

    if (!res.embeddings) {
      return NextResponse.json(
        { error: "Embedding generation failed or incomplete" },
        { status: 500 }
      );
    }

    const queryEmbedding = res.embeddings[0].values;

    const { data: results, error } = await supabase.rpc("match_documents", {
      query_embedding: queryEmbedding,
      match_threshold: 0.5,
      match_count: 5,
    });

    if (error) {
      return NextResponse.json({ error: error.message }, { status: 500 });
    }

    const context = results?.map((r: Result) => r.content).join("\n---\n") || "";

    const prompt = `
      You are a helpful assistant. Use ONLY the provided context to answer.
      If the answer is not in the context, say "I don't know".
      Context:
      ${context}
      Question:
      ${query}
    `;

    const response = await ai.models.generateContent({
      model: "gemini-3-flash-preview",
      contents: prompt,
    });

    const answer = response.text;

    return NextResponse.json({
      answer,
      sources: results,
    });
  } catch (err) {
    return NextResponse.json(
      { error: (err as Error).message || "Something went wrong" },
      { status: 500 }
    );
  }
}
