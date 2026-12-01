  {
    title: "Hosted vs self-run databases",
    body: "FAISS and Chroma run inside your backend, Qdrant can run on your machine or a server, and Pinecone runs in the provider's cloud. Hosted services remove operations work and add network latency, an API key to protect, usage limits and cost.",
  },
  {
    title: "Eventual consistency",
    body: "After you write to a distributed database, other readers may not see the change for a moment. Pinecone works this way, so VectorVerse waits briefly after adding or deleting records before it reports the new count.",
  },
  {
    title: "Managed indexes",
    body: "With Pinecone you do not choose Flat, HNSW or IVF, and you cannot tune them. The service decides. That is simpler to run, but you lose the control you had in the Indexing Studio.",
  },