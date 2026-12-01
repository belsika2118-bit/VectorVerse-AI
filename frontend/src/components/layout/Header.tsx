import { Menu, RefreshCw } from "lucide-react";
import { useLocation } from "react-router";
import StatusPill from "../common/StatusPill";
import { navItems } from "../../config/navigation";
import type { HealthState } from "../../hooks/useHealth";

interface HeaderProps {
  healthState: HealthState;
  onOpenMenu: () => void;
}

export default function Header({ healthState, onOpenMenu }: HeaderProps) {
  const { pathname } = useLocation();
  const { status, health, refresh } = healthState;
  const current = navItems.find((item) => item.path === pathname);

  const apiTone = status === "success" ? "ok" : status === "error" ? "bad" : "pending";
  const apiLabel =
    status === "success" ? "API online" : status === "error" ? "API offline" : "Checking API";

  const dbTone = status !== "success" ? "pending" : health?.database === "connected" ? "ok" : "bad";
  const dbLabel =
    status !== "success"
      ? "Database unknown"
      : health?.database === "connected"
        ? "Database connected"
        : "Database unavailable";

  return (
    <header className="sticky top-0 z-30 flex items-center gap-3 border-b border-slate-200 bg-white/90 px-4 py-3 backdrop-blur sm:px-6 lg:px-8">
      <button
        type="button"
        onClick={onOpenMenu}
        aria-label="Open navigation menu"
        className="rounded-lg p-2 text-navy-900 hover:bg-slate-100 lg:hidden"
      >
        <Menu className="h-6 w-6" aria-hidden="true" />
      </button>

      <h1 className="flex-1 truncate text-lg font-semibold text-navy-900">
        {current?.label ?? "VectorVerse AI"}
      </h1>

      <div className="hidden items-center gap-2 sm:flex" aria-live="polite">
        <StatusPill label={apiLabel} tone={apiTone} />
        <StatusPill label={dbLabel} tone={dbTone} />
      </div>

      <button
        type="button"
        onClick={() => refresh()}
        disabled={status === "loading"}
        aria-label="Refresh backend status"
        className="rounded-lg p-2 text-slate-600 hover:bg-slate-100 disabled:opacity-50"
      >
        <RefreshCw
          className={`h-5 w-5 ${status === "loading" ? "animate-spin" : ""}`}
          aria-hidden="true"
        />
      </button>
    </header>
  );
}