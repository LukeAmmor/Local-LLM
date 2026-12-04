/**
 * The whole app: who is signed in, which page is shown, and the threads.
 *
 * State kept here, above the pages:
 *   accounts + active  the signed-in accounts of this tab (lib/session.ts)
 *   view               "ask" or "records" (audit log / admin)
 *   threads            every user's questions and answers (useThreads)
 * No router: three pages, chosen by state. Signed out, or adding an
 * account: the login page.
 *
 * Any API call answered 401 (token expired, user deleted) signs out the
 * account of that token (api.ts reports it here).
 */
import { useEffect, useState } from "react";
import { X } from "lucide-react";
import { Sidebar, type View } from "@/components/Sidebar";
import { useLoad } from "@/hooks/useLoad";
import { useThreads } from "@/hooks/useThreads";
import { getDocuments, getMe, setUnauthorizedListener } from "@/lib/api";
import { loadSession, saveSession, withAccount, type Account } from "@/lib/session";
import { AdminPage } from "@/pages/AdminPage";
import { ChatPage } from "@/pages/ChatPage";
import { LoginPage } from "@/pages/LoginPage";

export default function App() {
  const [session, setSession] = useState(loadSession);
  const [adding, setAdding] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [view, setView] = useState<View>("ask");
  const { threads, ask, forget } = useThreads();

  const { accounts, active } = session;
  const account = accounts.find((a) => a.profile.username === active) ?? accounts[0] ?? null;
  const username = account?.profile.username ?? "";

  useEffect(() => saveSession(accounts, account?.profile.username ?? null), [accounts, account]);

  // Once, at start: refresh the stored profiles (an admin may have changed someone's groups).
  useEffect(() => {
    for (const { token } of loadSession().accounts) {
      getMe(token)
        .then((profile) => setSession((s) => ({ ...s, accounts: s.accounts.map((a) => (a.token === token ? { ...a, profile } : a)) })))
        .catch(() => {}); // 401: the listener below signs it out; server down: keep the stored profile
    }
  }, []);

  function signIn(newAccounts: Account[]) {
    setSession((s) => ({
      accounts: newAccounts.reduce(withAccount, s.accounts),
      active: newAccounts[0].profile.username,
    }));
    setAdding(false);
    setNotice(null);
  }

  function signOut(name: string, message?: string) {
    forget(name);
    setSession((s) => {
      const rest = s.accounts.filter((a) => a.profile.username !== name);
      return { accounts: rest, active: s.active === name ? (rest[0]?.profile.username ?? null) : s.active };
    });
    if (message) setNotice(message);
  }

  function signOutAll() {
    accounts.forEach((a) => forget(a.profile.username));
    setSession({ accounts: [], active: null });
  }

  useEffect(() => {
    setUnauthorizedListener((token) => {
      const expired = accounts.find((a) => a.token === token);
      if (expired) signOut(expired.profile.username, `${expired.profile.username} was signed out: the session expired. Sign in again.`);
    });
  }); // every render: the listener must see the current accounts

  // The documents the active user can search (the sidebar lists them, the source cards take their department colour).
  const documents = useLoad(() => (account ? getDocuments(account.token) : Promise.resolve([])), account?.token ?? "");
  const documentList = documents.data ?? [];
  const documentMap = new Map(documentList.map((d) => [d.doc_id, d]));

  if (!account || adding) {
    return <LoginPage onSignedIn={signIn} onCancel={account ? () => setAdding(false) : undefined} notice={notice} />;
  }

  const page = view === "records" && account.profile.role !== "employee" ? "records" : "ask";
  return (
    <div className="flex h-dvh overflow-hidden">
      <Sidebar
        account={account}
        accounts={accounts}
        documents={documentList}
        view={page}
        onView={setView}
        onSwitch={(name) => setSession((s) => ({ ...s, active: name }))}
        onAddAccount={() => setAdding(true)}
        onSignOut={() => signOut(username)}
        onSignOutAll={signOutAll}
      />
      <main className="flex min-w-0 flex-1 flex-col">
        {notice && (
          <div className="flex items-center justify-between gap-4 border-b bg-primary/8 px-6 py-2 text-[13px]">
            {notice}
            <button type="button" onClick={() => setNotice(null)} aria-label="Dismiss">
              <X className="size-4" />
            </button>
          </div>
        )}
        <div className="flex min-h-0 flex-1">
          {page === "ask" ? (
            <ChatPage
              key={username}
              account={account}
              entries={threads[username] ?? []}
              documents={documentMap}
              onAsk={(question) => ask(account, question)}
            />
          ) : (
            <AdminPage key={username} account={account} />
          )}
        </div>
      </main>
    </div>
  );
}
