export interface RoadmapStep {
  phase: number;
  name: string;
  done: boolean;
}

export const roadmap: RoadmapStep[] = [
  { phase: 1, name: "Project foundation", done: true },
  { phase: 2, name: "PostgreSQL and migrations", done: true },
  { phase: 3, name: "Frontend dashboard", done: true },
  { phase: 4, name: "Vector Fundamentals Lab", done: true },
  { phase: 5, name: "Embedding Generation Studio", done: true },
  { phase: 6, name: "Similarity Search Playground", done: false },
  { phase: 7, name: "FAISS integration and indexing", done: false },
];