import { NextResponse } from "next/server";
import { createClient } from "@supabase/supabase-js";
import { GoogleGenerativeAIEmbeddings } from "@langchain/google-genai";
import { GoogleGenerativeAI } from "@google/generative-ai";
import { TaskType } from "@google/generative-ai";

interface Result {
  id: number;
  content: string;
  similarity: number;
}

const supabase = createClient(
  process.env.NEXT_PUBLIC_SUPABASE_URL!,
  process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_DEFAULT_KEY!
);

const embeddings = new GoogleGenerativeAIEmbeddings({
  apiKey: process.env.GEMINI_API_KEY!,
  model: "gemini-embedding-001",
  taskType: TaskType.RETRIEVAL_QUERY,
});

const genAI = new GoogleGenerativeAI(process.env.GEMINI_API_KEY!);
const model = genAI.getGenerativeModel({ model: "gemini-3.1-flash-lite-preview" });

export async function POST(req: Request) {
  try {
    const { query } = await req.json();

    if (!query) {
      return NextResponse.json({ error: "No query provided" }, { status: 400 });
    }

    const emb = await embeddings.embedQuery(query);

    const { data: results, error } = await supabase.rpc("match_documents", {
      query_embedding: emb,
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

    const response = await model.generateContent(prompt);
    const answer = response.response.text();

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
