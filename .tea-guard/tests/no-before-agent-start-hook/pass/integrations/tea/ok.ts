export function register(pi: { on: (e: string, fn: () => void) => void }) {
  pi.on("context", () => {});
}
