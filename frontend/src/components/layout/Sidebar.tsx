import { NavLink } from "react-router";
import { Boxes } from "lucide-react";
import { navItems } from "../../config/navigation";

interface SidebarProps {
  /** Called after a link is clicked (used to close the mobile drawer). */
  onNavigate?: () => void;
}

export default function Sidebar({ onNavigate }: SidebarProps) {
  return (
    <div className="flex h-full flex-col bg-navy-900 text-white">
      <div className="flex items-center gap-3 px-5 py-5">
        <span className="rounded-xl bg-cyan-500 p-2">
          <Boxes className="h-6 w-6 text-navy-900" aria-hidden="true" />
        </span>
        <div>
          <p className="text-lg font-bold leading-tight">VectorVerse</p>
          <p className="text-xs text-cyan-200">AI Learning Platform</p>
        </div>
      </div>

      <nav aria-label="Main navigation" className="flex-1 overflow-y-auto px-3 pb-4">
        <ul className="space-y-1">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <li key={item.path}>
                <NavLink
                  to={item.path}
                  end={item.path === "/"}
                  onClick={onNavigate}
                  className={({ isActive }) =>
                    `flex items-center gap-3 rounded-xl px-3 py-2.5 text-sm font-medium transition-colors ${
                      isActive
                        ? "bg-cyan-500 text-navy-900"
                        : "text-navy-100 hover:bg-navy-700 hover:text-white"
                    }`
                  }
                >
                  <Icon className="h-5 w-5 shrink-0" aria-hidden="true" />
                  <span className="flex-1">{item.label}</span>
                  {!item.ready && (
                    <span className="rounded-full bg-white/10 px-2 py-0.5 text-[10px] uppercase tracking-wide">
                      Soon
                    </span>
                  )}
                </NavLink>
              </li>
            );
          })}
        </ul>
      </nav>
    </div>
  );
}