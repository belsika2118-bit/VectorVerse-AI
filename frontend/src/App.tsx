import { BrowserRouter, Route, Routes } from "react-router";
import ComingSoon from "./components/common/ComingSoon";
import AppLayout from "./components/layout/AppLayout";
import { navItems } from "./config/navigation";
import Dashboard from "./pages/Dashboard";
import DatabaseExplorer from "./pages/DatabaseExplorer";
import EmbeddingStudio from "./pages/EmbeddingStudio";
import IndexingStudio from "./pages/IndexingStudio";
import NotFound from "./pages/NotFound";
import Settings from "./pages/Settings";
import SimilarityPlayground from "./pages/SimilarityPlayground";
import VectorFundamentals from "./pages/VectorFundamentals";

// Pages that already exist are routed explicitly; everything else is a placeholder.
const builtPaths = new Set([
  "/", "/settings", "/vectors", "/embeddings", "/similarity", "/indexing", "/databases",
]);

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<AppLayout />}>
          <Route index element={<Dashboard />} />
          <Route path="/vectors" element={<VectorFundamentals />} />
          <Route path="/embeddings" element={<EmbeddingStudio />} />
          <Route path="/similarity" element={<SimilarityPlayground />} />
          <Route path="/indexing" element={<IndexingStudio />} />
          <Route path="/databases" element={<DatabaseExplorer />} />
          <Route path="/settings" element={<Settings />} />
          {navItems
            .filter((item) => !builtPaths.has(item.path))
            .map((item) => (
              <Route key={item.path} path={item.path} element={<ComingSoon item={item} />} />
            ))}
          <Route path="*" element={<NotFound />} />
        </Route>
      </Routes>
    </BrowserRouter>
  );
}