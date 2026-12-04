/**
 * The sign-in page: on the left a "ledger paper" panel that says what Folio
 * is, on the right the sign-in form.
 *
 * Demo mode (VITE_DEMO_USERS set, `npm run dev` only): a second form signs
 * in every demo account with the shared demo password, typed once. The
 * password is sent to the normal login endpoint, once per account, and then
 * forgotten; only the tokens are kept (lib/session.ts). If one account fails,
 * none is signed in, and the error says which one.
 *
 * Also used to add an account while signed in ("Sign in another account"):
 * `onCancel` then leads back.
 */
import { useState, type FormEvent } from "react";
import { ArrowLeft, FlaskConical } from "lucide-react";
import { Eyebrow, Wordmark } from "@/components/marks";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { describeError, login } from "@/lib/api";
import { DEMO_USERS, type Account } from "@/lib/session";

interface Props {
  onSignedIn: (accounts: Account[]) => void;
  onCancel?: () => void;
  notice: string | null;
}

const PROMISES = [
  ["Runs on this machine", "the documents, the search and the language model never leave it."],
  ["Cites its sources", "every answer points to the passages and pages it comes from."],
  ["Respects access rights", "each person searches only their own departments' documents."],
];

export function LoginPage({ onSignedIn, onCancel, notice }: Props) {
  return (
    <div className="grid min-h-dvh lg:grid-cols-[1.08fr_1fr]">
      <section className="ledger relative hidden flex-col justify-between overflow-hidden border-r bg-sidebar py-12 pr-14 pl-[6.75rem] lg:flex">
        <Wordmark large />
        <div>
          <Eyebrow className="animate-rise text-primary">Private knowledge assistant</Eyebrow>
          <h1 className="animate-rise mt-5 max-w-[30rem] font-serif text-[3.35rem] leading-[1.04] tracking-[-0.03em] [animation-delay:80ms]">
            Answers from your documents, <em className="text-primary">and only the ones you may read.</em>
          </h1>
          <ol className="mt-12 max-w-[28rem] space-y-4">
            {PROMISES.map(([title, text], i) => (
              <li key={title} className="animate-rise flex gap-4" style={{ animationDelay: `${180 + i * 80}ms` }}>
                <span className="pt-0.5 font-mono text-[11px] text-primary">0{i + 1}</span>
                <p className="text-[14.5px] leading-relaxed text-muted-foreground">
                  <span className="font-medium text-foreground">{title}:</span> {text}
                </p>
              </li>
            ))}
          </ol>
        </div>
        <p className="font-mono text-[10.5px] tracking-[0.06em] text-muted-foreground">
          bge-m3 · bge-reranker-v2-m3 · qwen3:8b — all local
        </p>
      </section>

      <section className="flex items-center justify-center px-6 py-12">
        <div className="animate-rise w-full max-w-sm [animation-delay:120ms]">
          <div className="mb-10 lg:hidden">
            <Wordmark />
          </div>
          {onCancel && (
            <button type="button" onClick={onCancel} className="mb-8 inline-flex items-center gap-1.5 text-sm text-muted-foreground hover:text-foreground">
              <ArrowLeft className="size-4" /> Back
            </button>
          )}
          <h2 className="font-serif text-[2rem] leading-tight tracking-[-0.02em]">{onCancel ? "Add an account" : "Sign in"}</h2>
          <p className="mt-1.5 text-sm text-muted-foreground">Use your Folio username and password.</p>
          {notice && <p className="mt-5 rounded-md border border-primary/30 bg-primary/8 px-3 py-2 text-[13px]">{notice}</p>}
          <SignInForm onSignedIn={onSignedIn} />
          {DEMO_USERS.length > 0 && <DemoSignIn onSignedIn={onSignedIn} />}
        </div>
      </section>
    </div>
  );
}

function SignInForm({ onSignedIn }: { onSignedIn: (accounts: Account[]) => void }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setPending(true);
    setError(null);
    try {
      const result = await login(username.trim(), password);
      onSignedIn([{ token: result.access_token, profile: result.user }]);
    } catch (e) {
      setError(describeError(e));
      setPending(false);
    }
    setPassword("");
  }

  return (
    <form onSubmit={submit} className="mt-8 space-y-4">
      <div className="space-y-1.5">
        <Label htmlFor="username">Username</Label>
        <Input id="username" autoComplete="username" autoFocus value={username} onChange={(e) => setUsername(e.target.value)} required />
      </div>
      <div className="space-y-1.5">
        <Label htmlFor="password">Password</Label>
        <Input id="password" type="password" autoComplete="current-password" value={password} onChange={(e) => setPassword(e.target.value)} required />
      </div>
      {error && <p className="text-[13px] text-destructive">{error}</p>}
      <Button type="submit" size="lg" className="w-full" disabled={pending}>
        {pending ? "Signing in…" : "Sign in"}
      </Button>
    </form>
  );
}

function DemoSignIn({ onSignedIn }: { onSignedIn: (accounts: Account[]) => void }) {
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [pending, setPending] = useState(false);

  async function submit(event: FormEvent) {
    event.preventDefault();
    setPending(true);
    setError(null);
    const results = await Promise.allSettled(DEMO_USERS.map((username) => login(username, password)));
    setPassword(""); // forget the password
    const failed = results.flatMap((r, i) => (r.status === "rejected" ? [`${DEMO_USERS[i]}: ${describeError(r.reason)}`] : []));
    if (failed.length) {
      setError(failed.join(" · "));
      setPending(false);
      return;
    }
    const accounts: Account[] = [];
    for (const r of results) if (r.status === "fulfilled") accounts.push({ token: r.value.access_token, profile: r.value.user });
    onSignedIn(accounts);
  }

  return (
    <div className="mt-10 rounded-xl border border-dashed p-4">
      <Eyebrow className="flex items-center gap-2">
        <FlaskConical className="size-3.5" /> Demo mode
      </Eyebrow>
      <p className="mt-2 text-[13px] leading-relaxed text-muted-foreground">
        Sign in every demo account with the shared demo password, then switch between them from the sidebar. The
        password is not kept.
      </p>
      <div className="mt-3 flex flex-wrap gap-1.5">
        {DEMO_USERS.map((u) => (
          <span key={u} className="rounded-[3px] bg-muted px-1.5 py-0.5 font-mono text-[11px]">{u}</span>
        ))}
      </div>
      <form onSubmit={submit} className="mt-4 flex gap-2">
        <Input type="password" placeholder="Demo password" aria-label="Demo password" autoComplete="off" value={password} onChange={(e) => setPassword(e.target.value)} required />
        <Button type="submit" variant="secondary" className="shrink-0" disabled={pending}>
          {pending ? "Signing in…" : "Sign in all"}
        </Button>
      </form>
      {error && <p className="mt-2 text-[12.5px] break-words text-destructive">{error}</p>}
    </div>
  );
}
