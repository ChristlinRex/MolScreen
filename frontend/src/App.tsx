import { useCallback, useState } from "react";
import { ApiError, session } from "./api";
import AuditPage from "./pages/AuditPage";
import LoginPage from "./pages/LoginPage";
import ScreenPage from "./pages/ScreenPage";

type Page = "screen" | "audit";

export default function App() {
  const [password, setPassword] = useState<string>(session.get());
  const [page, setPage] = useState<Page>("screen");

  const logout = useCallback(() => {
    session.clear();
    setPassword("");
  }, []);

  // Pages call this when the server rejects the stored password (changed, or expired by rotation).
  const onAuthError = useCallback(
    (e: unknown) => {
      if (e instanceof ApiError && e.status === 401) logout();
    },
    [logout],
  );

  if (!password) {
    return (
      <LoginPage
        onLogin={(pw) => {
          session.set(pw);
          setPassword(pw);
        }}
      />
    );
  }

  return (
    <div className="shell">
      <header className="topbar">
        <h1>MolScreen</h1>
        <nav aria-label="Pages">
          <button className={page === "screen" ? "tab active" : "tab"} onClick={() => setPage("screen")}>
            Screen
          </button>
          <button className={page === "audit" ? "tab active" : "tab"} onClick={() => setPage("audit")}>
            Cost &amp; accuracy audit
          </button>
        </nav>
        <button className="link" onClick={logout}>
          Sign out
        </button>
      </header>
      <main>
        {page === "screen" ? (
          <ScreenPage password={password} onAuthError={onAuthError} />
        ) : (
          <AuditPage password={password} onAuthError={onAuthError} />
        )}
      </main>
    </div>
  );
}
