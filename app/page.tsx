"use client";

import { useState } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

export default function Home() {
  const [query, setQuery] = useState("");
  const [response, setResponse] = useState<{ answer: string } | null>(null);
  const [loading, setLoading] = useState(false);

  const handleSearch = async (e: React.SubmitEvent) => {
    e.preventDefault();
    setLoading(true);

    try {
      const res = await fetch("/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query }),
      });
      const data = await res.json();
      setResponse(data);
    } catch (error) {
      console.error("Search failed:", error);
    } finally {
      setLoading(false);
    }
  };

  const markdownContent = response?.answer;

  return (
    <div className="min-h-screen p-8">
      <main className="max-w-3xl mx-auto space-y-8">

        {/* Search Input */}
        <form onSubmit={handleSearch} className="flex gap-2">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Types of easements..."
            className="flex-1 px-4 py-2 rounded-lg border focus"
          />
          <button
            type="submit"
            disabled={loading}
            className="px-6 py-2 rounded-lg font-bold border hover:cursor-pointer disabled:opacity-50"
          >
            {loading ? "Searching..." : "Search"}
          </button>
        </form>

        {/* Response Box */}
        <div className="p-6 border rounded-xl min-h-50">
          {markdownContent ? (
            <article className="prose">
              <ReactMarkdown remarkPlugins={[remarkGfm]}>
                {markdownContent}
              </ReactMarkdown>
            </article>
          ) : (
            <p className="italic">
              {loading ? "Waiting for LLM..." : "Response will appear here."}
            </p>
          )}
        </div>
      </main>
    </div>
  );
}
