  {
    title: "Payloads",
    body: "A Qdrant point is an id, a vector and a payload: any JSON stored with the vector. VectorVerse keeps your text and metadata in the payload and filters on it during the vector search.",
  },
  {
    title: "Local mode vs a Qdrant server",
    body: "Qdrant's Python client can run entirely inside your backend, saved to disk, but there it scans every vector exactly. A Qdrant server builds real HNSW graphs. VectorVerse shows which mode you are in, because the two behave differently.",
  },
  {
    title: "Why HNSW may not show on small data",
    body: "A Qdrant server builds its HNSW graph only after a collection is large enough. Below that threshold it scans exactly, so efSearch changes nothing. Approximate indexes matter when the data is large.",
  },