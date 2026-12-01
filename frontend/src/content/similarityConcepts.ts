import type { Concept } from "./vectorConcepts";

export const similarityConcepts: Concept[] = [
  {
    title: "Similarity vs distance",
    body: "A similarity score gets larger as items get closer (cosine, dot product). A distance gets smaller as items get closer (Euclidean, Manhattan). A score of 0.9 is excellent for cosine and terrible for distance. Always check which metric produced a score before interpreting it.",
  },
  {
    title: "Score ranges depend on the metric",
    body: "Cosine lives between -1 and 1. Euclidean and Manhattan distances run from 0 upward with no maximum. Dot product has no fixed range at all. Never compare a score from one metric to a score from another, or a score from one embedding model to another.",
  },
  {
    title: "Cosine similarity: direction only",
    body: "Cosine compares the angle between vectors and ignores their length. It is the usual default for text because the length of an embedding rarely carries meaning.",
    example: "cos([1, 2], [2, 4]) = 1.0: same direction, so identical to cosine.",
  },
  {
    title: "Euclidean distance: straight line",
    body: "The ordinary distance between two points. It reacts to length as well as direction.",
    example: "dist([1, 2], [2, 4]) = √5 ≈ 2.236",
  },
  {
    title: "Dot product: direction and length together",
    body: "Multiplies matching positions and adds them. Longer vectors score higher, so the result depends on magnitude and normalization. Use it with models trained for it, or after normalizing.",
    example: "[1, 2] · [2, 4] = 10, and [1, 2] · [20, 40] = 100: same direction, 10x the score.",
  },
  {
    title: "Manhattan distance: city blocks",
    body: "Adds up the absolute difference along each dimension. Included here for learning. It is rarely used for text embeddings.",
    example: "manhattan([1, 2], [2, 4]) = 1 + 2 = 3",
  },
  {
    title: "When do the metrics agree?",
    body: "For unit-length vectors, dot product equals cosine, and Euclidean distance squared equals 2 - 2 x cosine, so all three produce the same ranking. Many embedding models output normalized vectors, which is why the choice often matters less than people expect. When vectors have different lengths, the metrics can disagree.",
  },
  {
    title: "Not every database supports every metric",
    body: "Vector databases support different sets of metrics, and some indexes only support some metrics. For example, a database may offer cosine through normalization plus inner product instead of a native cosine. We will check what FAISS, ChromaDB, Qdrant and Pinecone really support when we integrate each one, rather than assuming.",
  },
];