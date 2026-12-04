/**
 * Load data from the API when a component appears (and again when `key`
 * changes): { data, error, loading, reload }.
 *
 * A result that arrives after the component changed key (another user,
 * another page of the audit log) is ignored, so an old answer never
 * overwrites a newer one.
 */
import { useEffect, useState } from "react";
import { describeError } from "@/lib/api";

export function useLoad<T>(load: () => Promise<T>, key: string) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);
  const [round, setRound] = useState(0); // reload() increments it, which runs the effect again

  useEffect(() => {
    let current = true;
    setLoading(true);
    setError(null);
    load()
      .then((value) => current && setData(value))
      .catch((e) => current && setError(describeError(e)))
      .finally(() => current && setLoading(false));
    return () => {
      current = false;
    };
  }, [key, round]); // not `load`: it is a new function at every render; `key` says when to load again

  return { data, error, loading, reload: () => setRound((r) => r + 1) };
}
