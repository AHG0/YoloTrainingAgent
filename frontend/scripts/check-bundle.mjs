import { readdir, stat } from "node:fs/promises";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../dist/assets/", import.meta.url));
const files = await readdir(root);
const budgets = { ".js": 600 * 1024, ".css": 100 * 1024 };
const violations = [];

for (const file of files) {
  const extension = Object.keys(budgets).find((candidate) => file.endsWith(candidate));
  if (!extension) continue;
  const size = (await stat(join(root, file))).size;
  if (size > budgets[extension]) {
    violations.push(`${file}: ${size} bytes exceeds ${budgets[extension]} bytes`);
  }
}

if (violations.length) {
  throw new Error(`Bundle budget exceeded:\n${violations.join("\n")}`);
}

console.log(`Bundle budget passed for ${files.length} generated assets.`);
