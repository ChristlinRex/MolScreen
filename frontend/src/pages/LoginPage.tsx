import { FormEvent, useState } from "react";
import { ApiError, checkPassword } from "../api";

export default function LoginPage({ onLogin }: { onLogin: (password: string) => void }) {
  const [pw, setPw] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function submit(e: FormEvent) {
    e.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await checkPassword(pw);
      onLogin(pw);
    } catch (err) {
      if (err instanceof ApiError && err.status === 401) setError("That password is not correct.");
      else setError(err instanceof Error ? err.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="login">
      <form onSubmit={submit} className="card login-card">
        <h1>MolScreen</h1>
        <p className="muted">Pharmaceutical pre-screening assistant. Enter the access password you were given.</p>
        <label htmlFor="pw">Password</label>
        <input
          id="pw"
          type="password"
          autoComplete="current-password"
          value={pw}
          onChange={(e) => setPw(e.target.value)}
          autoFocus
          required
        />
        {error && (
          <p role="alert" className="error-text">
            {error}
          </p>
        )}
        <button className="primary" disabled={busy || !pw}>
          {busy ? "Checking..." : "Continue"}
        </button>
      </form>
    </div>
  );
}
