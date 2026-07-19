export const BEIJING_TIME_ZONE = "Asia/Shanghai";

export function formatTime(value: string | null | undefined): string {
  if (!value) return "-";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return value;
  return new Intl.DateTimeFormat("zh-CN", {
    timeZone: BEIJING_TIME_ZONE,
    year: "numeric",
    month: "2-digit",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }).format(date).replace(/\//g, "-");
}

export function formatLogLine(line: string): string {
  return line.replace(/^\[([^\]]+)]/, (match, timestamp: string) => {
    const formatted = formatTime(timestamp);
    return formatted === timestamp ? match : `[${formatted}]`;
  });
}

export function normalizeTrainingLogs(lines: string[]): string[] {
  return lines
    .filter((line) => !line.includes("training still running; waiting for") || !line.includes("results.csv"))
    .map(formatLogLine);
}

export function formatJson(value: unknown): string {
  if (value == null) return "null";
  if (typeof value === "string") {
    try {
      return JSON.stringify(JSON.parse(value), null, 2);
    } catch {
      return value;
    }
  }
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}
