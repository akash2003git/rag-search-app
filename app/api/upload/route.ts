import { NextResponse } from "next/server";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { GoogleGenAI } from "@google/genai";
import { createClient } from "@supabase/supabase-js";

async function extractText(file: File): Promise<string> {
  const buffer = Buffer.from(await file.arrayBuffer());
  return buffer.toString("utf-8");
}

const supabase = createClient(
  process.env.NEXT_PUBLIC_SUPABASE_URL!,
  process.env.NEXT_PUBLIC_SUPABASE_PUBLISHABLE_DEFAULT_KEY!
);

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY!,
})

export async function POST(req: Request) {
  try {
    const formData = await req.formData();
    const file = formData.get("file") as File;

    if (!file) {
      return NextResponse.json({ error: "No file provided" }, { status: 400 });
    }

    const text = await extractText(file);

    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize: 800,
      chunkOverlap: 100,
    });

    const chunks = await splitter.splitText(text);

    const response = await ai.models.embedContent({
      model: "gemini-embedding-001",
      contents: chunks,
      config: { outputDimensionality: 768, taskType: 'RETRIEVAL_DOCUMENT' },
    });

    if (!response.embeddings || response.embeddings.length !== chunks.length) {
      return NextResponse.json(
        { error: "Embedding generation failed or incomplete" },
        { status: 500 }
      );
    }

    const rows = chunks.map((chunk, i) => ({
      content: chunk,
      embedding: response.embeddings![i].values,
    }));

    const { error: dbError } = await supabase.from("documents").insert(rows);

    if (dbError) {
      return NextResponse.json({ error: dbError.message }, { status: 500 });
    }

    return NextResponse.json({
      totalChunks: chunks.length,
    });
  } catch (err) {
    return NextResponse.json(
      { error: (err as Error).message || "Something went wrong" },
      { status: 500 }
    );
  }
}
