import { useCallback, useEffect, useRef, useState } from "react";
import axios from "axios";
import { FileUp, Trash2, X } from "lucide-react";
import Card from "../components/common/Card";
import {
  deleteDocument,
  indexDocument,
  listChunks,
  listDocuments,
  previewChunks,
  unindexDocument,
  uploadDocument,
} from "../services/documentApi";
import { fetchProviders, listIndexes } from "../services/vectorStoreApi";
import type { IndexInfo, ProviderInfo } from "../types/databases";
import type {
  ChunkListResponse,
  ChunkPreviewResponse,
  ChunkStrategy,
  DocumentItem,
} from "../types/documents";
import { getErrorMessage } from "../utils/errors";
import { parseIntStrict } from "../utils/params";

const PAGE = 10;
const MAX_UPLOAD = 2 * 1024 * 1024;
const inputClass =
  "w-full rounded-lg border border-slate-300 bg-white px-3 py-2 text-sm focus:border-cyan-500";
const primaryButton =
  "inline-flex items-center gap-2 rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700 disabled:opacity-60";

const friendly = (err: unknown) =>
  err instanceof Error && !axios.isAxiosError(err) ? err.message : getErrorMessage(err);

export default function DocumentLibrary() {
  const [docs, setDocs] = useState<DocumentItem[]>([]);
  const [providers, setProviders] = useState<ProviderInfo[]>([]);
  const [indexes, setIndexes] = useState<IndexInfo[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  // chunk settings (shared by upload and the Chunking Lab)
  const [strategy, setStrategy] = useState<ChunkStrategy>("paragraph");
  const [chunkSize, setChunkSize] = useState("800");
  const [chunkOverlap, setChunkOverlap] = useState("100");

  // upload
  const fileInput = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [title, setTitle] = useState("");
  const [uploading, setUploading] = useState(false);

  // chunking lab
  const [labText, setLabText] = useState("");
  const [lab, setLab] = useState<ChunkPreviewResponse | null>(null);
  const [labBusy, setLabBusy] = useState(false);

  // indexing target
  const [targetProvider, setTargetProvider] = useState("");
  const [targetIndex, setTargetIndex] = useState("");
  const [busyId, setBusyId] = useState<number | null>(null);

  // chunk viewer
  const [viewId, setViewId] = useState<number | null>(null);
  const [offset, setOffset] = useState(0);
  const [chunks, setChunks] = useState<ChunkListResponse | null>(null);

  const refreshDocs = useCallback(async (signal?: AbortSignal) => {
    try {
      setDocs(await listDocuments(signal));
    } catch (err) {
      if (!axios.isCancel(err)) setError(getErrorMessage(err));
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    refreshDocs(controller.signal);
    fetchProviders(controller.signal)
      .then((list) => {
        const usable = list.filter((p) => p.integrated && p.status === "available");
        setProviders(usable);
        setTargetProvider((prev) => prev || usable[0]?.provider || "");
      })
      .catch((err) => {
        if (!axios.isCancel(err)) setError(getErrorMessage(err));
      });
    return () => controller.abort();
  }, [refreshDocs]);

  useEffect(() => {
    if (!targetProvider) return;
    const controller = new AbortController();
    listIndexes(targetProvider, controller.signal)
      .then((list) => {
        setIndexes(list);
        setTargetIndex((prev) => (list.some((i) => i.name === prev) ? prev : list[0]?.name ?? ""));
      })
      .catch((err) => {
        if (!axios.isCancel(err)) setError(getErrorMessage(err));
      });
    return () => controller.abort();
  }, [targetProvider]);

  useEffect(() => {
    if (viewId === null) return;
    const controller = new AbortController();
    listChunks(viewId, offset, PAGE, controller.signal)
      .then(setChunks)
      .catch((err) => {
        if (!axios.isCancel(err)) setError(getErrorMessage(err));
      });
    return () => controller.abort();
  }, [viewId, offset]);

  const readSettings = () => {
    const size = parseIntStrict(chunkSize, "Chunk size", 100, 1500);
    const overlap = parseIntStrict(chunkOverlap, "Overlap", 0, Math.floor(size / 2));
    return { size, overlap };
  };

  const handleUpload = async () => {
    setError(null);
    setNotice(null);
    if (!file) return setError("Choose a .txt, .md or .pdf file.");
    if (file.size > MAX_UPLOAD) return setError("The file is larger than 2 MB.");
    try {
      const { size, overlap } = readSettings();
      setUploading(true);
      const doc = await uploadDocument(file, title.trim(), strategy, size, overlap);
      setNotice(`Uploaded "${doc.title}": ${doc.chunk_count} chunks stored in PostgreSQL.`);
      setFile(null);
      setTitle("");
      if (fileInput.current) fileInput.current.value = "";
      await refreshDocs();
    } catch (err) {
      setError(friendly(err));
    } finally {
      setUploading(false);
    }
  };

  const handlePreview = async () => {
    setError(null);
    if (!labText.trim()) return setError("Paste some text to split.");
    try {
      const { size, overlap } = readSettings();
      setLabBusy(true);
      setLab(await previewChunks(labText, strategy, size, overlap));
    } catch (err) {
      setError(friendly(err));
    } finally {
      setLabBusy(false);
    }
  };

  const handleIndex = async (doc: DocumentItem) => {
    setError(null);
    setNotice(null);
    if (!targetProvider || !targetIndex) return setError("Choose a database and an index first.");
    setBusyId(doc.id);
    try {
      const r = await indexDocument(doc.id, targetProvider, targetIndex);
      setNotice(
        `Indexed ${r.indexed} chunk(s) into ${targetProvider}/${targetIndex}` +
          (r.skipped ? ` (${r.skipped} were already there)` : "") +
          `. Embedding took ${r.embed_ms} ms, indexing ${r.index_ms} ms.`
      );
      await refreshDocs();
    } catch (err) {
      setError(friendly(err));
    } finally {
      setBusyId(null);
    }
  };

  const handleUnindex = async (doc: DocumentItem, provider: string, indexName: string) => {
    setError(null);
    setNotice(null);
    try {
      const r = await unindexDocument(doc.id, provider, indexName);
      setNotice(`Removed ${r.removed} vector(s) from ${provider}/${indexName}.`);
      await refreshDocs();
    } catch (err) {
      setError(friendly(err));
    }
  };

  const handleDelete = async (doc: DocumentItem) => {
    if (!window.confirm(`Delete "${doc.title}", its chunks, and its vectors in every index?`)) return;
    setError(null);
    setNotice(null);
    try {
      const r = await deleteDocument(doc.id);
      setNotice(
        `Deleted ${r.deleted_chunks} chunk(s) and ${r.vectors_removed} vector(s).` +
          (r.cleanup_failures.length ? ` Could not clean up: ${r.cleanup_failures.join("; ")}` : "")
      );
      if (viewId === doc.id) {
        setViewId(null);
        setChunks(null);
      }
      await refreshDocs();
    } catch (err) {
      setError(friendly(err));
    }
  };

  const viewedDoc = docs.find((d) => d.id === viewId);

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-bold text-navy-900">Document Library</h2>
        <p className="mt-1 text-slate-600">
          Upload documents, split them into chunks, store them in PostgreSQL, and link every chunk to its
          vector in a vector database. Semantic search over them comes in the next phase.
        </p>
      </div>

      <div aria-live="polite" className="space-y-2">
        {notice && (
          <p role="status" className="rounded-lg bg-emerald-50 px-3 py-2 text-sm text-emerald-800">{notice}</p>
        )}
        {error && (
          <p role="alert" className="rounded-lg bg-red-50 px-3 py-2 text-sm font-medium text-red-700">{error}</p>
        )}
      </div>

      <Card title="1. Chunk settings">
        <div className="grid gap-4 sm:grid-cols-3">
          <div>
            <label htmlFor="c-strategy" className="mb-1 block text-sm font-medium text-slate-700">Strategy</label>
            <select id="c-strategy" value={strategy} onChange={(e) => setStrategy(e.target.value as ChunkStrategy)} className={inputClass}>
              <option value="paragraph">Paragraph (pack whole paragraphs)</option>
              <option value="fixed">Fixed (sliding window)</option>
            </select>
          </div>
          <div>
            <label htmlFor="c-size" className="mb-1 block text-sm font-medium text-slate-700">Chunk size (100 to 1500 characters)</label>
            <input id="c-size" inputMode="numeric" value={chunkSize} onChange={(e) => setChunkSize(e.target.value)} className={`${inputClass} font-mono`} />
          </div>
          <div>
            <label htmlFor="c-overlap" className="mb-1 block text-sm font-medium text-slate-700">Overlap (0 to half the size)</label>
            <input id="c-overlap" inputMode="numeric" value={chunkOverlap} onChange={(e) => setChunkOverlap(e.target.value)} className={`${inputClass} font-mono`} />
          </div>
        </div>
        <p className="mt-3 text-xs text-slate-500">
          Overlap repeats the end of a chunk at the start of the next one. The paragraph strategy uses it only
          to split paragraphs that are bigger than the chunk size.
        </p>
      </Card>

      <div className="grid gap-6 xl:grid-cols-2">
        <Card title="2a. Upload a document">
          <div className="space-y-3">
            <div>
              <label htmlFor="d-file" className="mb-1 block text-sm font-medium text-slate-700">File (.txt, .md or text-based .pdf, up to 2 MB)</label>
              <input
                id="d-file"
                ref={fileInput}
                type="file"
                accept=".txt,.md,.pdf"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
                className="block w-full text-sm text-slate-700"
              />
            </div>
            <div>
              <label htmlFor="d-title" className="mb-1 block text-sm font-medium text-slate-700">Title (optional)</label>
              <input id="d-title" value={title} onChange={(e) => setTitle(e.target.value)} maxLength={200} className={inputClass} />
            </div>
            <button type="button" onClick={handleUpload} disabled={uploading} className={primaryButton}>
              <FileUp className="h-4 w-4" aria-hidden="true" />
              {uploading ? "Reading and chunking…" : "Upload and chunk"}
            </button>
            <p className="text-xs text-slate-500">
              Only the extracted text is kept. The file itself is not saved. Scanned PDFs have no text to extract.
            </p>
          </div>
        </Card>

        <Card title="2b. Chunking Lab (nothing is saved)">
          <div className="space-y-3">
            <div>
              <label htmlFor="lab-text" className="mb-1 block text-sm font-medium text-slate-700">Paste text</label>
              <textarea id="lab-text" rows={5} value={labText} onChange={(e) => setLabText(e.target.value)} className={inputClass} />
            </div>
            <button type="button" onClick={handlePreview} disabled={labBusy} className={primaryButton}>
              {labBusy ? "Splitting…" : "Preview chunks"}
            </button>
            {lab && (
              <div className="space-y-2" aria-live="polite">
                <p className="text-xs text-slate-600">
                  {lab.total_chunks} chunk(s), about {lab.average_chars} characters each
                  {lab.shown < lab.total_chunks ? ` (showing the first ${lab.shown})` : ""}.
                </p>
                <ol className="max-h-72 space-y-2 overflow-y-auto">
                  {lab.chunks.map((c) => (
                    <li key={c.index} className="rounded-xl bg-slate-50 p-3 text-sm">
                      <p className="mb-1 text-[11px] text-slate-500">
                        #{c.index} · characters {c.char_start} to {c.char_end} · {c.word_count} words
                      </p>
                      <p className="whitespace-pre-wrap">{c.text}</p>
                    </li>
                  ))}
                </ol>
              </div>
            )}
          </div>
        </Card>
      </div>

      <Card title="3. Index into a vector database">
        {providers.length === 0 ? (
          <p className="text-sm text-slate-600">No vector database is available. Check the Database Explorer.</p>
        ) : (
          <div className="space-y-3">
            <div className="grid gap-4 sm:grid-cols-2">
              <div>
                <label htmlFor="t-provider" className="mb-1 block text-sm font-medium text-slate-700">Database</label>
                <select id="t-provider" value={targetProvider} onChange={(e) => setTargetProvider(e.target.value)} className={inputClass}>
                  {providers.map((p) => (
                    <option key={p.provider} value={p.provider}>{p.label}</option>
                  ))}
                </select>
              </div>
              <div>
                <label htmlFor="t-index" className="mb-1 block text-sm font-medium text-slate-700">Index</label>
                <select id="t-index" value={targetIndex} onChange={(e) => setTargetIndex(e.target.value)} className={inputClass}>
                  {indexes.length === 0 && <option value="">No indexes: create one in the Database Explorer</option>}
                  {indexes.map((i) => (
                    <option key={i.name} value={i.name}>{i.name} ({i.metric}, {i.count} records)</option>
                  ))}
                </select>
              </div>
            </div>
            <p className="text-xs text-slate-500">
              Chunks are embedded with the index's own model. Chunks already in that index are skipped.
            </p>
            {targetProvider === "pinecone" && (
              <p role="note" className="rounded-lg bg-amber-50 px-3 py-2 text-xs text-amber-900">
                Pinecone is a cloud service. Indexing here sends your chunk text to Pinecone. Do not index
                confidential documents there.
              </p>
            )}
          </div>
        )}
      </Card>

      <Card title="Your documents">
        {docs.length === 0 ? (
          <p className="rounded-xl border border-dashed border-slate-300 bg-slate-50 px-4 py-6 text-center text-sm text-slate-500">
            No documents yet. Upload one above.
          </p>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full min-w-[760px] text-left text-sm">
              <caption className="sr-only">Uploaded documents</caption>
              <thead>
                <tr className="border-b border-slate-200 text-xs text-slate-500">
                  <th scope="col" className="py-2">Title</th>
                  <th scope="col" className="py-2">Chunks</th>
                  <th scope="col" className="py-2">Settings</th>
                  <th scope="col" className="py-2">Indexed in</th>
                  <th scope="col" className="py-2"><span className="sr-only">Actions</span></th>
                </tr>
              </thead>
              <tbody>
                {docs.map((d) => (
                  <tr key={d.id} className="border-b border-slate-100 align-top">
                    <td className="py-2 pr-3">
                      <span className="block font-medium text-navy-900">{d.title}</span>
                      <span className="block text-[11px] text-slate-500">
                        {d.filename} · {(d.size_bytes / 1024).toFixed(1)} KB · {d.text_chars.toLocaleString()} characters
                      </span>
                    </td>
                    <td className="py-2 pr-3 font-mono text-xs">{d.chunk_count}</td>
                    <td className="py-2 pr-3 text-xs text-slate-600">
                      {d.chunk_strategy}, {d.chunk_size}/{d.chunk_overlap}
                    </td>
                    <td className="py-2 pr-3">
                      {d.indexed_in.length === 0 ? (
                        <span className="text-xs text-slate-500">not indexed</span>
                      ) : (
                        <ul className="space-y-1">
                          {d.indexed_in.map((t) => (
                            <li key={`${t.provider}/${t.index_name}`} className="flex items-center gap-1 text-xs">
                              <span className="rounded-full bg-cyan-50 px-2 py-0.5 font-mono text-cyan-800">
                                {t.provider}/{t.index_name} ({t.chunks})
                              </span>
                              <button
                                type="button"
                                aria-label={`Remove ${d.title} from ${t.provider}/${t.index_name}`}
                                onClick={() => handleUnindex(d, t.provider, t.index_name)}
                                className="rounded p-0.5 text-slate-500 hover:bg-slate-100 hover:text-red-700"
                              >
                                <X className="h-3.5 w-3.5" aria-hidden="true" />
                              </button>
                            </li>
                          ))}
                        </ul>
                      )}
                    </td>
                    <td className="py-2">
                      <div className="flex flex-wrap gap-2">
                        <button
                          type="button"
                          onClick={() => { setViewId(d.id); setOffset(0); setChunks(null); }}
                          className="rounded-lg px-3 py-1 text-xs ring-1 ring-slate-300 hover:bg-slate-50"
                        >
                          View chunks
                        </button>
                        <button
                          type="button"
                          onClick={() => handleIndex(d)}
                          disabled={busyId === d.id || !targetIndex}
                          className="rounded-lg bg-navy-900 px-3 py-1 text-xs font-medium text-white hover:bg-navy-700 disabled:opacity-60"
                        >
                          {busyId === d.id ? "Indexing…" : "Index"}
                        </button>
                        <button
                          type="button"
                          onClick={() => handleDelete(d)}
                          aria-label={`Delete ${d.title}`}
                          className="rounded-lg p-1.5 text-red-700 ring-1 ring-red-300 hover:bg-red-50"
                        >
                          <Trash2 className="h-4 w-4" aria-hidden="true" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      {viewedDoc && chunks && (
        <Card title={`Chunks of "${viewedDoc.title}"`}>
          <ol className="space-y-2">
            {chunks.items.map((c) => (
              <li key={c.id} className="rounded-xl bg-slate-50 p-3 text-sm">
                <p className="mb-1 text-[11px] text-slate-500">
                  #{c.chunk_index} · characters {c.char_start} to {c.char_end} · {c.word_count} words · chunk id {c.id}
                </p>
                <p className="whitespace-pre-wrap">{c.text}</p>
              </li>
            ))}
          </ol>
          <div className="mt-3 flex items-center justify-between text-xs text-slate-600">
            <span>
              Showing {chunks.offset + 1} to {Math.min(chunks.offset + PAGE, chunks.total)} of {chunks.total}
            </span>
            <span className="flex gap-2">
              <button type="button" disabled={offset === 0} onClick={() => setOffset(Math.max(0, offset - PAGE))} className="rounded-lg px-3 py-1 ring-1 ring-slate-300 disabled:opacity-50">Previous</button>
              <button type="button" disabled={offset + PAGE >= chunks.total} onClick={() => setOffset(offset + PAGE)} className="rounded-lg px-3 py-1 ring-1 ring-slate-300 disabled:opacity-50">Next</button>
            </span>
          </div>
        </Card>
      )}

      <Card title="Core concepts">
        <div className="divide-y divide-slate-100">
          {[
            {
              title: "Why split documents into chunks?",
              body: "One embedding per document blurs every topic together. Chunks give each idea its own vector, so search can return the passage that answers the question.",
            },
            {
              title: "Chunk size and overlap",
              body: "Small chunks are precise but lose context. Large chunks keep context but blur topics. Overlap repeats a little text across the boundary so a sentence is not cut off from the sentence before it.",
            },
            {
              title: "PostgreSQL plus a vector database",
              body: "PostgreSQL stores documents, chunk text and offsets. The vector database stores vectors. The chunk_embeddings table links the two by id, so a search hit can be turned back into a document, a title and a position.",
            },
            {
              title: "Orphans",
              body: "If a PostgreSQL row is deleted but its vector is not (or the reverse), the stores disagree. VectorVerse cleans up on delete and flags any orphan it still meets during search.",
            },
          ].map((c) => (
            <details key={c.title} className="py-3">
              <summary className="cursor-pointer text-sm font-semibold text-navy-900">{c.title}</summary>
              <p className="mt-2 text-sm text-slate-600">{c.body}</p>
            </details>
          ))}
        </div>
      </Card>
    </div>
  );
}