import { Clock } from "lucide-react";
import type { NavItem } from "../../config/navigation";
import Card from "./Card";

export default function ComingSoon({ item }: { item: NavItem }) {
  const Icon = item.icon;
  return (
    <div className="mx-auto max-w-2xl">
      <Card>
        <div className="flex flex-col items-center py-8 text-center">
          <span className="rounded-2xl bg-cyan-50 p-4 text-cyan-600">
            <Icon className="h-8 w-8" aria-hidden="true" />
          </span>
          <h1 className="mt-4 text-2xl font-bold text-navy-900">{item.label}</h1>
          <p className="mt-2 max-w-md text-slate-600">{item.description}</p>
          <p className="mt-6 inline-flex items-center gap-2 rounded-full bg-slate-100 px-4 py-2 text-sm font-medium text-slate-700">
            <Clock className="h-4 w-4" aria-hidden="true" />
            Coming soon: built in Phase {item.phase}
          </p>
        </div>
      </Card>
    </div>
  );
}