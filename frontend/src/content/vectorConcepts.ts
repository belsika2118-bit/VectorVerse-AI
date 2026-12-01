export interface Concept {
  title: string;
  body: string;
  example?: string;
}

export const vectorConcepts: Concept[] = [
  {
    title: "Scalar vs vector",
    body: "A scalar is a single number. A vector is an ordered list of numbers. Order matters: [3, 4] and [4, 3] are different vectors.",
    example: "Scalar: 5 (a temperature).  Vector: [3, 4] (3 steps east, 4 steps north).",
  },
  {
    title: "Vector dimensions",
    body: "The dimension is how many numbers the vector holds. 1-D is a point on a line, 2-D a point on a plane, 3-D a point in space. Higher dimensions cannot be drawn, but all the math works the same way.",
    example: "[7] is 1-D, [3, 4] is 2-D, [3, 4, 5] is 3-D.",
  },
  {
    title: "Vector spaces",
    body: "A vector space is the set of all possible vectors of a given dimension, along with the operations (addition, scaling) that work on them. Embeddings live in a high-dimensional vector space where meaning becomes position.",
  },
  {
    title: "Magnitude and direction",
    body: "A vector has a length (magnitude) and a direction. The magnitude comes from the Pythagorean theorem applied to every dimension.",
    example: "|[3, 4]| = √(3² + 4²) = √25 = 5",
  },
  {
    title: "Addition and subtraction",
    body: "Add or subtract matching positions. Both vectors must have the same dimension. A − B is the arrow from B to A.",
    example: "[3, 4] + [1, 2] = [4, 6]   and   [3, 4] − [1, 2] = [2, 2]",
  },
  {
    title: "Dot product",
    body: "Multiply matching positions and add the results. Positive means the vectors point in a similar direction, zero means perpendicular, negative means opposite. It is the foundation of similarity search.",
    example: "[3, 4] · [1, 2] = 3×1 + 4×2 = 11",
  },
  {
    title: "Normalization",
    body: "Divide a vector by its magnitude to get a unit vector (length 1) that keeps only the direction. For unit vectors, dot product equals cosine similarity.",
    example: "[3, 4] ÷ 5 = [0.6, 0.8]",
  },
  {
    title: "Text as vectors",
    body: "Computers cannot compare meaning directly, so text is converted to numbers. A toy method counts words; real embedding models learn dense vectors where similar meanings sit close together. You will generate real ones in Phase 5.",
    example: "Toy vocabulary [cat, dog, pizza]: \"dog\" → [0, 1, 0].",
  },
  {
    title: "Images as vectors",
    body: "An image is a grid of pixel values. A 28×28 grayscale image has 784 pixels, which can be flattened into a 784-number vector. Modern image models learn much more useful vectors than raw pixels (Phase 15).",
  },
  {
    title: "High-dimensional vector spaces",
    body: "Embedding models typically output hundreds or thousands of numbers per item. You cannot visualize this, but magnitude, dot product and normalization are exactly the same formulas, just with more terms.",
  },
];