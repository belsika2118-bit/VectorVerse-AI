import type { Concept } from "./vectorConcepts";

export const indexingConcepts: Concept[] = [
  {
    title: "What is vector indexing?",
    body: "An index is a data structure built over your vectors so that searching them is faster than comparing the query with every vector. Building it costs time once; every later search gets cheaper.",
  },
  {
    title: "Exact search (Flat)",
    body: "A Flat index compares the query with every stored vector. The answer is always correct, but the cost grows linearly with the number of vectors. It is the right choice for small collections and it is the ground truth that approximate indexes are measured against.",
  },
  {
    title: "Approximate nearest neighbor (ANN)",
    body: "ANN indexes skip most vectors and look only where the true neighbours probably are. They are much faster on large datasets, but they may miss some of the true nearest neighbours. That is why we measure recall.",
  },
  {
    title: "HNSW",
    body: "A layered graph. Every vector links to nearby vectors. A search jumps greedily through sparse upper layers, then explores the neighbourhood in the bottom layer. M controls links per node, efConstruction controls build effort, efSearch controls how many candidates each query explores.",
    example: "Higher efSearch → higher recall, higher latency.",
  },
  {
    title: "IVF",
    body: "Inverted file index. Training runs k-means to create nlist clusters, and every vector is filed under its nearest cluster. A query scans only the nprobe nearest clusters. nprobe = nlist scans everything, so the result is exact again. It needs enough vectors to train (at least nlist, ideally about 39 per cluster).",
    example: "nlist = 64, nprobe = 4 → scan roughly 4/64 of the data.",
  },
  {
    title: "Index construction vs querying",
    body: "Construction (build, and for IVF training) happens when data is added or the index is rebuilt. Querying happens on every search. Approximate indexes shift cost from query time to build time and memory.",
  },
  {
    title: "Recall@K",
    body: "The fraction of the true top-K neighbours that the approximate search also returned, averaged over many queries. 1.0 means nothing was missed. Recall is measured against an exact Flat search on the same data and metric.",
    example: "exact top-5 = {7,12,3,40,9}, approximate = {7,12,3,9,55} → recall@5 = 4/5 = 0.8",
  },
  {
    title: "Latency and throughput",
    body: "Latency is the time one query takes. This page measures single-query latency, repeats the measurement, and reports the mean and the 95th percentile. QPS (queries per second) here is simply 1000 / mean latency for one query at a time, not a multi-user load test.",
  },
  {
    title: "Why results depend on your machine",
    body: "Timings depend on CPU, cores, memory, the FAISS build, dataset size, dimension and parameters. The hardware used is shown next to every result. Compare runs only when those match, and never treat one run as a universal truth.",
  },
  {
    title: "FAISS vs a full vector database",
    body: "FAISS is a library: it finds neighbours quickly but does not store text or metadata, filter, or manage users. Vector databases such as Chroma and Qdrant wrap indexes like these with storage, metadata filtering and an API. You will compare them in Phases 8 and 9.",
  },
];