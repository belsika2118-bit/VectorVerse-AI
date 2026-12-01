import {
  Binary,
  Calculator,
  Database,
  FileSearch,
  Gauge,
  GitCompareArrows,
  GraduationCap,
  Layers,
  LayoutDashboard,
  ListChecks,
  Settings,
  SlidersHorizontal,
  Sparkles,
  TrendingUp,
  type LucideIcon,
} from "lucide-react";

export interface NavItem {
  label: string;
  path: string;
  icon: LucideIcon;
  description: string;
  /** True once the page is really built. Unbuilt pages show a "Soon" badge. */
  ready: boolean;
  /** The roadmap phase that builds this page. */
  phase: number;
}

export const navItems: NavItem[] = [
  { label: "Dashboard", path: "/", icon: LayoutDashboard, ready: true, phase: 3,
    description: "Your learning and system overview." },
  { label: "Learning Center", path: "/learning", icon: GraduationCap, ready: false, phase: 16,
    description: "Structured lessons from beginner to advanced, with exercises." },
  { label: "Vector Fundamentals", path: "/vectors", icon: Binary, ready: true, phase: 4,
    description: "Experiment with vector math: magnitude, dot product, normalization." },
  { label: "Embedding Studio", path: "/embeddings", icon: Calculator, ready: true, phase: 5,
    description: "Turn sentences into real embeddings and inspect them." },
  { label: "Similarity Playground", path: "/similarity", icon: GitCompareArrows, ready: true, phase: 6,
    description: "Compare cosine, Euclidean, dot product and Manhattan metrics." },
  { label: "Indexing Studio", path: "/indexing", icon: Layers, ready: true, phase: 7,
    description: "Compare exact and approximate search with FAISS." },
  { label: "Database Explorer", path: "/databases", icon: Database, ready: true, phase: 7,
    description: "Explore vector databases. FAISS is live; ChromaDB, Qdrant and Pinecone follow in Phases 8 to 10." },
  { label: "Semantic Search", path: "/semantic-search", icon: FileSearch, ready: false, phase: 12,
    description: "Upload documents and search them by meaning." },
  { label: "Advanced Search", path: "/advanced-search", icon: SlidersHorizontal, ready: false, phase: 13,
    description: "Filters, thresholds, hybrid search and reranking." },
  { label: "Benchmark Center", path: "/benchmarks", icon: Gauge, ready: false, phase: 14,
    description: "Measure and compare real vector database performance." },
  { label: "AI Applications", path: "/applications", icon: Sparkles, ready: false, phase: 15,
    description: "Semantic search, recommendations, image search and RAG." },
  { label: "Quizzes", path: "/quizzes", icon: ListChecks, ready: false, phase: 16,
    description: "Test your knowledge with scored quizzes." },
  { label: "Progress", path: "/progress", icon: TrendingUp, ready: false, phase: 16,
    description: "Track completed lessons and quiz results." },
  { label: "Settings", path: "/settings", icon: Settings, ready: true, phase: 3,
    description: "Backend connection details." },
];