export function register(pi: { on: (e: string, fn: () => void) => void }) {
  pi.on("before_agent_start", () => {});
}
