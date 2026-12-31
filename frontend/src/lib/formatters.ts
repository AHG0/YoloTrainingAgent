export const BEIJING_TIME_ZONE = "Asia/Shanghai";

const TASK_LABELS: Record<string, string> = {
  water_leak: "漏水检测",
  person_detect: "人体检测",
  person: "人体检测",
  person_detection: "人体检测",
  human: "人体检测",
  sleep: "睡岗检测",
  fall: "跌倒检测",
  ppe: "防护装备检测",
  custom: "自定义检测",
  phone: "手机使用",
  phone_use: "手机使用",
  mobile_phone: "手机使用",
};

export function taskLabel(value: string): string {
  return TASK_LABELS[value] ?? value.replace(/_/g, " ");
}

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
