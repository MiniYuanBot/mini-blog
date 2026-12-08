/** Parse every Mermaid code block under src/content (or the given files) and
 * report syntax errors with file:line locations. This only checks syntax;
 * layout and theme colours still need a look in the browser.
 *
 * Usage: node scripts/check-mermaid.mjs [file.md ...]
 */
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { join, relative, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkMdx from 'remark-mdx';
import { visit } from 'unist-util-visit';

function contentFiles(directory) {
  if (!existsSync(directory)) return [];
  return readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const path = join(directory, entry.name);
    return entry.isDirectory() ? contentFiles(path) : entry.isFile() && /\.mdx?$/.test(entry.name) ? [path] : [];
  });
}

/** Mermaid's parser pulls in DOMPurify, which needs a DOM to install hooks.
 * Parsing never sanitizes anything, so stub the hook API before loading it.
 */
async function loadMermaid() {
  const require = createRequire(import.meta.url);
  const entry = require.resolve('mermaid');
  const purifyEntry = createRequire(entry).resolve('dompurify').replace(/purify\.cjs\.js$/, 'purify.es.mjs');
  const { default: purify } = await import(pathToFileURL(purifyEntry).href);
  Object.assign(purify, { addHook() {}, removeHook() {}, removeHooks() {}, sanitize: (value) => value });
  const { default: mermaid } = await import(pathToFileURL(entry).href);
  mermaid.initialize({ startOnLoad: false });
  return mermaid;
}

export function collectMermaid(paths, root = process.cwd()) {
  const blocks = [];
  for (const path of paths) {
    const source = readFileSync(path, 'utf8').replace(/^﻿?---\r?\n[\s\S]*?\r?\n---(?:\r?\n|$)/, (frontmatter) => frontmatter.replace(/[^\r\n]/g, ' '));
    const parser = unified().use(remarkParse);
    if (path.endsWith('.mdx')) parser.use(remarkMdx);
    visit(parser.parse(source), 'code', (node) => {
      if (node.lang === 'mermaid') blocks.push({ location: `${relative(root, path)}:${node.position?.start.line || 1}`, source: node.value });
    });
  }
  return blocks;
}

async function main() {
  const root = process.cwd();
  const args = process.argv.slice(2);
  const paths = args.length ? args.map((path) => resolve(root, path)) : contentFiles(join(root, 'src/content'));
  const blocks = collectMermaid(paths, root);
  const mermaid = await loadMermaid();
  let failures = 0;
  for (const block of blocks) {
    try { await mermaid.parse(block.source); }
    catch (error) {
      failures++;
      console.error(`${block.location}: ${String(error?.message || error).split('\n').slice(0, 4).join(' | ')}`);
    }
  }
  console.log(`Checked ${blocks.length} Mermaid block(s) in ${paths.length} file(s): ${failures} error(s).`);
  process.exitCode = failures ? 1 : 0;
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) await main();
