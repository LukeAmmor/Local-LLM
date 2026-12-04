/**
 * cn(): join CSS class names, and let the last Tailwind class win on conflicts.
 *
 * clsx joins the names and skips false/undefined (cn("a", isOn && "b")).
 * tailwind-merge removes conflicting Tailwind classes: cn("p-2", "p-4") gives "p-4".
 * Every shadcn component uses it, so callers can override its classes.
 */
import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}
