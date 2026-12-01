  {
    title: "Metadata filtering",
    body: "A vector database can limit a search to records whose metadata matches, for example tag = animals. ChromaDB applies the filter together with the vector search. FAISS cannot filter at all, so filtering would have to happen in your own code after the search, which can leave you with fewer than K results.",
  },
  {
    title: "Collections",
    body: "ChromaDB groups records into named collections. A VectorVerse index is one collection: it remembers its embedding model, its metric and its HNSW settings. A collection's distance metric cannot be changed after creation.",
  },
  {
    title: "Library vs database, in practice",
    body: "With FAISS, VectorVerse had to store texts, save files and rebuild the index on every delete. With ChromaDB those jobs belong to the database. Compare the two providers on the same sentences and notice what you no longer have to build yourself.",
  },