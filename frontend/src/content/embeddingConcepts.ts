import type { Concept } from "./vectorConcepts";

export const embeddingConcepts: Concept[] = [
  {
    title: "What are embeddings?",
    body: "An embedding is a vector produced by a neural network so that meaning becomes position. Texts with similar meaning get nearby vectors; unrelated texts get distant ones.",
    example: "\"cat on a mat\" and \"kitten on a rug\" land close together. \"stock market crash\" lands far away.",
  },
  {
    title: "Why are embeddings important in GenAI?",
    body: "Computers cannot compare meaning directly, but they can compare numbers very quickly. Semantic search, recommendations and RAG all work by embedding everything, embedding the query, and finding the nearest vectors.",
  },
  {
    title: "Word embeddings vs sentence embeddings",
    body: "Word embeddings assign one fixed vector per word, so \"bank\" is the same in \"river bank\" and \"bank loan\". Sentence embeddings produce one vector for the whole text using its context, so word order and neighbouring words change the result.",
  },
  {
    title: "How a sentence becomes a vector",
    body: "A tokenizer splits the text into sub-word tokens. A transformer turns each token into a context-aware vector. Pooling (usually averaging) merges them into one sentence vector. Some models then normalize it to length 1.",
  },
  {
    title: "Embedding dimensions",
    body: "The dimension is how many numbers the model outputs per text. It is a property of the model: different models can have different dimensions, and vectors from different models can never be compared, even if the sizes match. This page always shows the dimension read from the real output.",
  },
  {
    title: "Token limits and truncation",
    body: "Every model has a maximum number of tokens it reads. Anything beyond that is silently cut off before embedding, so the end of a long text does not influence its vector. The studio shows token counts and warns when text is truncated.",
  },
  {
    title: "Why do similar sentences have similar vectors?",
    body: "Models are trained on enormous numbers of sentence pairs so that paraphrases are pulled together and unrelated pairs are pushed apart. The vector is a compressed summary of meaning, and cosine similarity measures how closely two summaries point the same way.",
  },
  {
    title: "Limits to keep in mind",
    body: "Similarity is not understanding. Models can score negations (\"I like it\" vs \"I don't like it\") as very similar, struggle with rare domain terms, and only capture the kinds of similarity they were trained on. Always test on your own data.",
  },
];