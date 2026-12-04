/**
 * Types of the settings Vite reads from frontend/.env.* files (only names
 * starting with VITE_ reach the browser code).
 */
interface ImportMetaEnv {
  readonly VITE_DEMO_USERS?: string; // comma-separated demo usernames: shows the demo sign-in
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
