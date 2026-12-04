/**
 * Light and dark mode.
 *
 * The theme is the "dark" class on <html>: index.css defines the colours of
 * both. The choice is remembered in localStorage; the first visit follows
 * the system setting. A small script in index.html applies it before the
 * page is drawn, so a dark-mode user never sees a white flash.
 */

export type Theme = "light" | "dark";

const KEY = "folio.theme";

export function currentTheme(): Theme {
  return document.documentElement.classList.contains("dark") ? "dark" : "light";
}

export function setTheme(theme: Theme): void {
  const root = document.documentElement;
  root.classList.add("theme-fade"); // colours cross-fade (index.css), then the class is removed
  root.classList.toggle("dark", theme === "dark");
  window.setTimeout(() => root.classList.remove("theme-fade"), 350);
  try {
    localStorage.setItem(KEY, theme);
  } catch {
    // storage blocked: the choice lasts until the page is reloaded
  }
}
