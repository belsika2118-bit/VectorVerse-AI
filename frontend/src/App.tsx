import { BrowserRouter, Route, Routes } from "react-router";
import ComingSoon from "./components/common/ComingSoon";
import AppLayout from "./components/layout/AppLayout";
import { navItems } from "./config/navigation";
import Dashboard from "./pages/Dashboard";
import NotFound from "./pages/NotFound";
import Settings from "./pages/Settings";
import VectorFundamentals from "./pages/VectorFundamentals";

// Pages that already exist are routed explicitly; everything else is a placeholder.
const builtPaths = new Set(["/", "/settings", "/vectors"]);

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route element={<AppLayout />}>
          <Route index element={<Dashboard />} />
          <Route path="/vectors" element={<VectorFundamentals />} />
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