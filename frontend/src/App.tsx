/**
 * The whole app: who is signed in, which page is shown, and the chats.
 *
 * State kept here, above the pages:
 *   accounts + active  the signed-in accounts of this tab (lib/session.ts)
 *   view               "ask" or "records" (audit log / admin)
 *   chats              every signed-in user's chats, stored by the backend (useChats)
 * No router: three pages, chosen by state. Signed out, or adding an
 * account: the login page. Each user has their own chat list, loaded with
 * their own token when they become the active account.
 *
 * Any API call answered 401 (token expired, user deleted) signs out the
 * account of that token (api.ts reports it here).
 */
import { useEffect, useState } from "react";
import { X } from "lucide-react";
import { Sidebar, type View } from "@/components/Sidebar";
import { isBusy, NO_CHATS, useChats } from "@/hooks/useChats";
import { useLoad } from "@/hooks/useLoad";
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
  const chats = useChats();

  const { accounts, active } = session;
  const account = accounts.find((a) => a.profile.username === active) ?? accounts[0] ?? null;
  const username = account?.profile.username ?? "";

  useEffect(() => saveSession(accounts, account?.profile.username ?? null), [accounts, account]);

  // The active user's chat list: loaded once per user, with their own token.
  useEffect(() => {
    if (account) chats.ensureList(account);
  }, [account?.token]); // not `chats`: it is a new object at every render; the token says when to load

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
    chats.forget(name);
    setSession((s) => {
      const rest = s.accounts.filter((a) => a.profile.username !== name);
      return { accounts: rest, active: s.active === name ? (rest[0]?.profile.username ?? null) : s.active };
    });
    if (message) setNotice(message);
  }

  function signOutAll() {
    accounts.forEach((a) => chats.forget(a.profile.username));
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
  const mine = chats.users[username] ?? NO_CHATS;
  const shown = mine.active === null ? null : (mine.chats[mine.active] ?? null);
  const busy = isBusy(mine);
  return (
    <div className="flex h-dvh overflow-hidden">
      <Sidebar
        account={account}
        accounts={accounts}
        documents={documentList}
        view={page}
        onView={setView}
        chats={mine.list}
        chatsError={mine.listError}
        activeChat={mine.active}
        onNewChat={() => {
          chats.startNew(username);
          setView("ask");
        }}
        onOpenChat={(id) => {
          chats.open(account, id);
          setView("ask");
        }}
        onRenameChat={(id, title) => chats.rename(account, id, title)}
        onDeleteChat={(id) => chats.remove(account, id)}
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
              key={`${username}:${mine.active ?? "new"}`}
              account={account}
              chat={shown}
              entries={shown?.entries ?? (mine.active === null ? mine.draft : [])}
              loading={mine.active !== null && !shown && mine.loading === mine.active}
              error={mine.active !== null && !shown ? mine.openError : null}
              busy={busy}
              documents={documentMap}
              onAsk={(question) => {
                if (!busy) chats.ask(account, mine.active, question); // one question at a time per user
              }}
              onNewChat={() => chats.startNew(username)}
              onContinue={() => (mine.active === null ? Promise.resolve() : chats.continueWithSummary(account, mine.active))}
            />
          ) : (
            <AdminPage key={username} account={account} />
          )}
        </div>
      </main>
    </div>
  );
}
