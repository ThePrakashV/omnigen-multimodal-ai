// One conversation id per browser tab. The server keeps the chat history under this id,
// so a page refresh can restore the chat. Allowed characters match the backend rule.
const KEY = "omnigen_conversation_id";
const VALID = /^[A-Za-z0-9_-]{1,64}$/;

export function newConversationId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }
  return `${Date.now().toString(36)}-${Math.random().toString(36).slice(2)}`;
}

export function storeConversationId(id: string): void {
  try {
    sessionStorage.setItem(KEY, id);
  } catch {
    // ignore: the app still works for this page load
  }
}

export function getOrCreateConversationId(): string {
  try {
    const stored = sessionStorage.getItem(KEY);
    if (stored && VALID.test(stored)) return stored;
  } catch {
    // storage blocked, fall through and create a fresh id
  }
  const id = newConversationId();
  storeConversationId(id);
  return id;
}