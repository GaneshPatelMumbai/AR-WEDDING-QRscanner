/**
 * Publishes both `main` (source code) and `gh-pages` (built `dist/` live site)
 * to the authenticated user's GitHub repository (`<user>/AR-WEDDING-QRscanner`)
 * and enables public GitHub Pages via the official `gh` CLI Git Data API.
 */
import { execFile } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { promisify } from 'node:util';

const execFileAsync = promisify(execFile);

const REPO_NAME = process.env.GITHUB_REPO_NAME || 'AR-WEDDING-QRscanner';
const rootDir = process.cwd();
const distDir = path.join(rootDir, 'dist');

if (!fs.existsSync(path.join(distDir, 'index.html'))) {
  throw new Error('dist/index.html not found. Run `npm run build` first.');
}

function resolveGhLauncher() {
  const skillGhCmd = path.join(
    os.homedir(),
    '.gemini',
    'config',
    'plugins',
    'github',
    'skills',
    'github',
    'scripts',
    'gh.cmd'
  );
  if (process.platform === 'win32' && fs.existsSync(skillGhCmd)) {
    return { isWinCmd: true, cmdPath: skillGhCmd };
  }
  return { isWinCmd: false, cmdPath: 'gh' };
}

const ghLauncher = resolveGhLauncher();

async function ghApi(endpoint, method = 'GET', bodyObj = null) {
  const args = ['api', endpoint, '--method', method];
  let tempFile = null;
  try {
    if (bodyObj !== null) {
      tempFile = path.join(
        os.tmpdir(),
        `gh-payload-${Date.now()}-${Math.random().toString(36).slice(2)}.json`
      );
      fs.writeFileSync(tempFile, JSON.stringify(bodyObj), 'utf8');
      args.push('--input', tempFile);
    }

    let stdout;
    if (ghLauncher.isWinCmd) {
      const cmdLine = `"${ghLauncher.cmdPath}" ${args.map((a) => `"${a}"`).join(' ')}`;
      const res = await execFileAsync('cmd.exe', ['/d', '/s', '/c', `"${cmdLine}"`], {
        windowsVerbatimArguments: true,
        encoding: 'utf8',
        maxBuffer: 64 * 1024 * 1024,
      });
      stdout = res.stdout;
    } else {
      const res = await execFileAsync(ghLauncher.cmdPath, args, {
        encoding: 'utf8',
        maxBuffer: 64 * 1024 * 1024,
      });
      stdout = res.stdout;
    }
    return stdout ? JSON.parse(stdout) : null;
  } finally {
    if (tempFile && fs.existsSync(tempFile)) {
      fs.rmSync(tempFile, { force: true });
    }
  }
}

function gitBlobSha1(buf) {
  const header = Buffer.from(`blob ${buf.length}\0`, 'utf8');
  return crypto.createHash('sha1').update(header).update(buf).digest('hex');
}

function walkFiles(baseDir, ignoreSet = new Set()) {
  const results = [];
  function visit(curr) {
    for (const entry of fs.readdirSync(curr, { withFileTypes: true })) {
      if (ignoreSet.has(entry.name)) continue;
      const full = path.join(curr, entry.name);
      const rel = path.relative(baseDir, full).split(path.sep).join('/');
      if (entry.isDirectory()) {
        visit(full);
      } else if (entry.isFile()) {
        results.push({ rel, full });
      }
    }
  }
  visit(baseDir);
  return results;
}

async function mapPool(items, concurrency, workerFn) {
  const results = new Array(items.length);
  let idx = 0;
  async function runner() {
    while (idx < items.length) {
      const cur = idx++;
      results[cur] = await workerFn(items[cur], cur);
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, items.length) }, runner));
  return results;
}

async function ensureRepoExists(owner) {
  const fullRepo = `${owner}/${REPO_NAME}`;
  try {
    const repo = await ghApi(`repos/${fullRepo}`);
    console.log(`Found existing repository: ${repo.html_url}`);
    return fullRepo;
  } catch {
    console.log(`Creating public repository ${fullRepo}...`);
    const created = await ghApi('user/repos', 'POST', {
      name: REPO_NAME,
      description:
        'Mobile-first 6DoF World-Mapped WebAR Indian Wedding Invitation (Three.js, 8th Wall SLAM, WebXR ARCore & Blender 3D models)',
      private: false,
      auto_init: true,
      has_issues: true,
      has_pages: true,
    });
    console.log(`Created public repository: ${created.html_url}`);
    // Brief pause for GitHub's initial auto_init commit to settle
    await new Promise((r) => setTimeout(r, 1500));
    return fullRepo;
  }
}

async function publishBranch({ repo, branch, sourceDir, ignoreNames, commitMessage, extraFiles = [] }) {
  console.log(`\n=== Publishing branch '${branch}' to ${repo} ===`);

  let parentCommitSha = null;
  let baseTreeSha = null;
  let branchExists = false;

  try {
    const refData = await ghApi(`repos/${repo}/git/ref/heads/${branch}`);
    parentCommitSha = refData.object.sha;
    const parentCommit = await ghApi(`repos/${repo}/git/commits/${parentCommitSha}`);
    baseTreeSha = parentCommit.tree.sha;
    branchExists = true;
  } catch {
    // Branch does not exist yet (e.g. first-time gh-pages); fall back to main commit for blob cache
    try {
      const mainRef = await ghApi(`repos/${repo}/git/ref/heads/main`);
      const mainCommit = await ghApi(`repos/${repo}/git/commits/${mainRef.object.sha}`);
      baseTreeSha = mainCommit.tree.sha;
    } catch {
      baseTreeSha = null;
    }
  }

  const existingBlobShas = new Map();
  if (baseTreeSha) {
    try {
      const existingTree = await ghApi(`repos/${repo}/git/trees/${baseTreeSha}?recursive=1`);
      if (Array.isArray(existingTree?.tree)) {
        for (const item of existingTree.tree) {
          if (item.type === 'blob') {
            existingBlobShas.set(item.path, item.sha);
          }
        }
      }
    } catch {
      // ignore
    }
  }

  const localFiles = walkFiles(sourceDir, ignoreNames);
  for (const extra of extraFiles) {
    localFiles.push(extra);
  }

  let uploadedCount = 0;
  let reusedCount = 0;

  // Upload blobs with concurrency = 5 for fast parallel publishing
  const treeEntries = await mapPool(localFiles, 5, async (file) => {
    const buf = file.contentBuffer ?? fs.readFileSync(file.full);
    const localSha = gitBlobSha1(buf);
    if (existingBlobShas.get(file.rel) === localSha) {
      reusedCount++;
      return {
        path: file.rel,
        mode: '100644',
        type: 'blob',
        sha: localSha,
      };
    }

    const blobRes = await ghApi(`repos/${repo}/git/blobs`, 'POST', {
      content: buf.toString('base64'),
      encoding: 'base64',
    });
    uploadedCount++;
    console.log(`  Uploaded ${file.rel} (${(buf.length / 1024).toFixed(1)} KB)`);
    return {
      path: file.rel,
      mode: '100644',
      type: 'blob',
      sha: blobRes.sha,
    };
  });

  // Build clean root tree (omitting base_tree ensures exact directory snapshot with zero stale files)
  const newTree = await ghApi(`repos/${repo}/git/trees`, 'POST', {
    tree: treeEntries,
  });

  const commitPayload = {
    message: commitMessage,
    tree: newTree.sha,
    parents: parentCommitSha ? [parentCommitSha] : [],
  };
  const newCommit = await ghApi(`repos/${repo}/git/commits`, 'POST', commitPayload);

  if (branchExists) {
    await ghApi(`repos/${repo}/git/refs/heads/${branch}`, 'PATCH', {
      sha: newCommit.sha,
      force: false,
    });
  } else {
    await ghApi(`repos/${repo}/git/refs`, 'POST', {
      ref: `refs/heads/${branch}`,
      sha: newCommit.sha,
    });
  }

  console.log(
    `  Published '${branch}' -> ${newCommit.sha.slice(0, 7)} (${uploadedCount} uploaded, ${reusedCount} reused)`
  );
  return newCommit.sha;
}

const user = await ghApi('user');
const owner = process.env.GITHUB_OWNER || user.login;
const fullRepo = await ensureRepoExists(owner);
const liveUrl = `https://${owner.toLowerCase()}.github.io/${REPO_NAME}/`;

// Set repository homepage URL so visitors on GitHub immediately see the clickable live link
await ghApi(`repos/${fullRepo}`, 'PATCH', {
  homepage: liveUrl,
}).catch(() => {});

await publishBranch({
  repo: fullRepo,
  branch: 'main',
  sourceDir: rootDir,
  ignoreNames: new Set(['.git', 'node_modules', 'dist', 'test-results', '.gh-pages-deploy']),
  commitMessage:
    'Upgrade WebAR 6DoF world-mapping stability, shake lock, continuous SLAM/keyframe tracking & zero-lag GPU performance',
});

await publishBranch({
  repo: fullRepo,
  branch: 'gh-pages',
  sourceDir: distDir,
  ignoreNames: new Set(['.git']),
  extraFiles: [{ rel: '.nojekyll', contentBuffer: Buffer.alloc(0) }],
  commitMessage: 'Deploy shake-proof world-mapped & GPU-optimized WebAR wedding invitation',
});

// Enable or update GitHub Pages serving from gh-pages root
try {
  await ghApi(`repos/${fullRepo}/pages`, 'POST', {
    source: { branch: 'gh-pages', path: '/' },
  });
  console.log('\nEnabled GitHub Pages from branch gh-pages (/).');
} catch {
  await ghApi(`repos/${fullRepo}/pages`, 'PUT', {
    source: { branch: 'gh-pages', path: '/' },
  }).catch(() => {});
}

const pagesInfo = await ghApi(`repos/${fullRepo}/pages`).catch(() => ({ html_url: liveUrl, status: 'building' }));
console.log(`\nRepository URL : https://github.com/${fullRepo}`);
console.log(`Live AR Website: ${pagesInfo.html_url || liveUrl} (status: ${pagesInfo.status || 'queued'})`);
