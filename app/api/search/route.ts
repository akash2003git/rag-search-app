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
  process.env.SUPABASE_SERVICE_ROLE_KEY!,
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
      You are a knowledgeable assistant. Answer the user's question using the provided context when relevant.

      Instructions:
      - If the context is sufficient, base your answer primarily on it
      - If the context is partially relevant, combine it with your own knowledge and clearly distinguish between the two
      - If the context is not relevant, answer from your own knowledge and state that clearly
      - Always be concise, accurate, and well-structured

      Context:
      ${context}

      Question:
      ${query}

      Source Note
      - Answered using: Context / Own Knowledge / Both
      - Context relevance: High / Partial / None
      - What came from context: (brief mention)
      - What came from own knowledge: (brief mention, if any)
      `;

    const response = await ai.models.generateContent({
      model: "gemini-3.1-flash-lite-preview",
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
