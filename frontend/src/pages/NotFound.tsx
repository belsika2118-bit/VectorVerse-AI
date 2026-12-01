import { Link } from "react-router";
import Card from "../components/common/Card";

export default function NotFound() {
  return (
    <div className="mx-auto max-w-xl">
      <Card>
        <div className="py-6 text-center">
          <h2 className="text-2xl font-bold text-navy-900">Page not found</h2>
          <p className="mt-2 text-slate-600">That address doesn't match any page.</p>
          <Link
            to="/"
            className="mt-4 inline-block rounded-lg bg-navy-900 px-4 py-2 text-sm font-medium text-white hover:bg-navy-700"
          >
            Back to dashboard
          </Link>
        </div>
      </Card>
    </div>
  );
}