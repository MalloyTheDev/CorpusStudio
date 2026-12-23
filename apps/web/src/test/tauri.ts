/** Test stand-in for the Tauri bridge: each command is answered by a handler the test supplies. */
export type Handler = (args: any) => unknown;

let handlers: Record<string, Handler> = {};

/** Every command sent since the bridge was installed, in order. */
export const calls: { command: string; args: any }[] = [];

export async function invoke(command: string, args?: unknown): Promise<unknown> {
  calls.push({ command, args });
  const handler = handlers[command];
  if (!handler) throw new Error(`no test handler for the ${command} command`);
  return handler(args);
}

/** Make isTauri() true and answer engine commands with `next`. Call again to add or replace handlers. */
export function setTauri(next: Record<string, Handler>): void {
  handlers = { ...handlers, ...next };
  (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__ = {};
}

export function removeTauri(): void {
  handlers = {};
  calls.length = 0;
  delete (window as unknown as Record<string, unknown>).__TAURI_INTERNALS__;
}

/** A promise a test settles by hand, for checking what the screen does while a command runs. */
export function deferred<T>() {
  let resolve!: (value: T) => void;
  let reject!: (reason: unknown) => void;
  const promise = new Promise<T>((res, rej) => {
    resolve = res;
    reject = rej;
  });
  return { promise, resolve, reject };
}
