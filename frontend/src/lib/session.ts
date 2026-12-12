/**
 * The signed-in accounts of this browser tab, kept in sessionStorage.
 *
 * Several accounts can be signed in at once, so the demo can switch users
 * in one click. What is kept: each account's login token and profile, and
 * which account is active. Never a password. sessionStorage is cleared when
 * the tab closes, and other tabs do not see it. The tokens also expire on
 * the server (RAG_JWT_EXPIRE_MINUTES).
 *
 * Demo mode: VITE_DEMO_USERS lists the demo usernames (`npm run dev` reads it
 * from frontend/.env.development, the Docker image from a build argument). The
 * login page then offers to sign them all in with the shared demo password
 * (typed once, then forgotten).
 */
import type { Profile } from "./types";

export interface Account {
  token: string;
  profile: Profile;
}

const ACCOUNTS_KEY = "folio.accounts";
const ACTIVE_KEY = "folio.active";

export const DEMO_USERS: string[] = (import.meta.env.VITE_DEMO_USERS ?? "")
  .split(",")
  .map((name: string) => name.trim())
  .filter(Boolean);

export function loadSession(): { accounts: Account[]; active: string | null } {
  try {
    const accounts: Account[] = JSON.parse(sessionStorage.getItem(ACCOUNTS_KEY) ?? "[]");
    const active = sessionStorage.getItem(ACTIVE_KEY);
    return { accounts, active: accounts.some((a) => a.profile.username === active) ? active : null };
  } catch {
    return { accounts: [], active: null }; // storage blocked or damaged: start signed out
  }
}

export function saveSession(accounts: Account[], active: string | null): void {
  try {
    sessionStorage.setItem(ACCOUNTS_KEY, JSON.stringify(accounts));
    if (active) sessionStorage.setItem(ACTIVE_KEY, active);
    else sessionStorage.removeItem(ACTIVE_KEY);
  } catch {
    // storage blocked: the accounts last until the page is reloaded
  }
}

/** Add an account, or replace the same user's old token. */
export function withAccount(accounts: Account[], account: Account): Account[] {
  const others = accounts.filter((a) => a.profile.username !== account.profile.username);
  const demoOrder = (a: Account) => {
    const i = DEMO_USERS.indexOf(a.profile.username);
    return i === -1 ? DEMO_USERS.length : i;
  };
  return [...others, account].sort((a, b) => demoOrder(a) - demoOrder(b)); // demo users in their listed order
}
