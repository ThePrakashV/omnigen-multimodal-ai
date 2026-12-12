// sessionStorage: survives page refresh, cleared when the tab closes.
// Every access is wrapped in try/catch because storage can be blocked by the browser.
const KEY = "omnigen_access_token";

export function getStoredToken(): string | null {
  try {
    return sessionStorage.getItem(KEY);
  } catch {
    return null;
  }
}

export function storeToken(token: string): void {
  try {
    sessionStorage.setItem(KEY, token);
  } catch {
    // ignore: the app still works for this page load
  }
}

export function clearToken(): void {
  try {
    sessionStorage.removeItem(KEY);
  } catch {
    // ignore
  }
}