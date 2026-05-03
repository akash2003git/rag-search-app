import { NextResponse } from "next/server";
import { RecursiveCharacterTextSplitter } from "@langchain/textsplitters";
import { GoogleGenAI } from "@google/genai";
import { createClient } from "@supabase/supabase-js";
import { extractRawText } from 'mammoth';

const supabase = createClient(
  process.env.NEXT_PUBLIC_SUPABASE_URL!,
  process.env.SUPABASE_SERVICE_ROLE_KEY!,
);

const ai = new GoogleGenAI({
  apiKey: process.env.GEMINI_API_KEY!,
})

type PDFTextRun = {
  T: string;
};

type PDFText = {
  R: PDFTextRun[];
};

type PDFPage = {
  Texts: PDFText[];
};

type PDFData = {
  Pages: PDFPage[];
};

async function extractTextFromFile(file: File, buffer: Buffer): Promise<string> {
  const fileName = file.name.toLowerCase();

  if (fileName.endsWith(".pdf")) {
    const PDFParser = (await import("pdf2json")).default;

    return new Promise((resolve, reject) => {
      const pdfParser = new PDFParser(null, true);

      pdfParser.on(
        "pdfParser_dataError",
        (error) =>
          reject(new Error(`PDF parsing error ${error}`))
      );

      pdfParser.on("pdfParser_dataReady", (pdfData: PDFData) => {
        try {
          let fullText = "";

          pdfData.Pages?.forEach((page) =>
            page.Texts?.forEach((text) =>
              text.R?.forEach((r) => {
                if (r.T) {
                  fullText += decodeURIComponent(r.T) + " ";
                }
              })
            )
          );

          resolve(fullText.trim());
        } catch (error) {
          reject(
            new Error(
              `Error extracting text: ${(error as Error).message}`
            )
          );
        }
      });

      pdfParser.parseBuffer(buffer);
    });
  }

  if (fileName.endsWith(".docx")) {
    const result = await extractRawText({ buffer });
    return result.value;
  }

  if (fileName.endsWith(".txt")) {
    return buffer.toString("utf-8");
  }

  throw new Error("Unsupported file type.");
}

export async function POST(req: Request) {
  try {
    const formData = await req.formData();
    const file = formData.get("file") as File;

    if (!file) {
      return NextResponse.json({ error: "No file provided" }, { status: 400 });
    }

    if (file.size > 5 * 1024 * 1024) {
      return NextResponse.json(
        { error: "File too large (max 5MB)" },
        { status: 400 }
      );
    }

    const fileBuffer = Buffer.from(await file.arrayBuffer());
    const text = await extractTextFromFile(file, fileBuffer);

    if (!text || text.trim().length === 0) {
      return NextResponse.json({ error: "No text extracted" }, { status: 400 });
    }

    const splitter = new RecursiveCharacterTextSplitter({
      chunkSize: 800,
      chunkOverlap: 100,
    });

    const chunks = await splitter.splitText(text);

    if (chunks.length > 500) {
      return NextResponse.json(
        { error: "Document too large. Please upload smaller files." },
        { status: 400 }
      );
    }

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

    const documentId = crypto.randomUUID();
    const uploadDate = new Date().toISOString();
    const filePath = `${documentId}.${file.name.split('.').pop() || 'bin'}`;

    const { error: storageError } = await supabase
      .storage
      .from('documents')
      .upload(filePath, fileBuffer, {
        contentType: file.type || 'application/octet-stream',
        upsert: false,
      });

    if (storageError) {
      const msg = storageError.message || 'Supabase error during file storage'
      return NextResponse.json({
        success: false,
        error: `Failed to store file: ${msg}`
      }, { status: 500 });
    }

    const { data: urlData } = supabase.storage
      .from('documents')
      .getPublicUrl(filePath);

    const rows = chunks.map((chunk, i) => ({
      content: chunk,
      embedding: response.embeddings![i].values,
      file_path: filePath,
      file_url: urlData.publicUrl,
      metadata: {
        source: file.name,
        document_id: documentId,
        file_name: file.name,
        file_type: file.type || file.name.split('.').pop(),
        file_size: file.size,
        upload_date: uploadDate,
        chunk_index: i,
        total_chunks: chunks.length,
        file_path: filePath,
        file_url: urlData.publicUrl,
      },
    }));

    const { error: dbError } = await supabase.from("documents").insert(rows);

    if (dbError) {
      await supabase.storage.from("documents").remove([filePath]);
      return NextResponse.json({ error: dbError.message }, { status: 500 });
    }

    return NextResponse.json({
      success: true,
      documentId,
      fileName: file.name,
      fileUrl: urlData.publicUrl,
      chunks: chunks.length,
      textLength: text.length,
    });
  } catch (err) {
    return NextResponse.json(
      { success: false, error: (err as Error).message || "Failed to process file" },
      { status: 500 }
    );
  }
}
