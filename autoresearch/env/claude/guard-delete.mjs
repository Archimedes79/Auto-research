// Guard against broad deletes by an agent (Claude Code PreToolUse hook: exit 2 refuses the tool call).
// Written after 2026-12-08: `rm -rf C*/` in Git Bash, beside a stray folder named "C:", deleted drive C.
// It reads the command text only. It cannot see what a script or a program deletes on its own.
//
//   node guard-delete.mjs              the hook: reads the tool call as JSON on stdin
//   node guard-delete.mjs --install    adds the hook to ~/.claude/settings.json (run by the user)
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/** Words and simple commands of a shell text; quotes are removed, backslashes stay (Windows paths). */
function segments(text) {
  const out = [[]];
  let word = '';
  let has = false;
  let quote = '';
  const endWord = () => { if (has) out[out.length - 1].push(word); word = ''; has = false; };
  const endSeg = () => { endWord(); if (out[out.length - 1].length) out.push([]); };
  for (let i = 0; i < text.length; i++) {
    const c = text[i];
    if (quote) { if (c === quote) quote = ''; else word += c; continue; }
    if (c === '"' || c === "'") { quote = c; has = true; continue; }
    if (c === '\\' && !/^([a-z]:|\$env:)|\\/i.test(word) && ' \n"\''.includes(text[i + 1] ?? 'x')) { if (text[i + 1] !== '\n') { word += text[i + 1]; has = true; } i++; continue; }
    if (';|\n()`{}'.includes(c) && !(c === '{' && word.endsWith('$')) && !(c === '}' && word.includes('${'))) { endSeg(); continue; }
    if (c === '&' && !word.endsWith('>') && text[i + 1] !== '>') { endSeg(); continue; }
    if (c === ' ' || c === '\t' || c === '\r') { endWord(); continue; }
    word += c;
    has = true;
  }
  endWord();
  return out.filter((s) => s.length);
}

const norm = (a) => a.replace(/\\/g, '/');

/** A target that is a drive, a mount, a home folder, or a folder directly on a drive. */
function isBroad(arg) {
  const a = norm(arg).replace(/^\/\/\?\//, '');
  const tail = '/*(\\*[^/]*)?$';
  const home = '(~|\\$HOME|\\$\\{HOME\\}|\\$env:(USERPROFILE|HOMEDRIVE|SystemDrive|HOMEPATH)|\\$\\{?USERPROFILE\\}?|%(USERPROFILE|HOMEDRIVE|SystemDrive|HOMEPATH)%)';
  const drive = '([a-z]:|(/mnt)?/[a-z]|/cygdrive/[a-z])';
  return [
    '^/+(\\*[^/]*)?$',
    `^[a-z]:${tail}`,
    `^(/mnt|/cygdrive)${tail}`,
    `^${drive}${tail}`,
    `^${home}${tail}`,
    `^${drive}/[^/]+${tail}`,                       // C:/Auto-research, /mnt/d/data
    `^${drive}/users/[^/]+${tail}`,                 // a whole user folder
    `^/(home|root|usr|etc|var|opt)(/[^/]+)?/?\\*$`, // inside WSL
    '^/(home|usr|etc|var|opt|home/[^/]+|root)/*$',
    '^\\$\\{?[A-Za-z_]\\w*\\}?/+(\\*[^/]*)?$',      // "$DIR/" or "$DIR/*": the root when DIR is empty
  ].some((p) => new RegExp(p, 'i').test(a));
}

/** A pattern whose first part is a wildcard without ./ : it may expand to "C:/". */
function isLooseGlob(arg) {
  const a = norm(arg);
  if (/^(\/|[a-z]:|~|\$|\.\/|\.\.\/)/i.test(a)) return false;
  const first = a.split('/')[0];
  if (!/[*?[]/.test(first)) return false;
  return a.endsWith('/') || /^\.?\*+$/.test(first);
}

const base = (w) => norm(w).split('/').pop().toLowerCase().replace(/\.(exe|cmd)$/, '');

export function reason(command, depth = 0) {
  if (typeof command !== 'string' || !command) return null;
  let movedBroad = '';
  let deletes = false;
  for (const seg of segments(command)) {
    // a command given as one string (bash -c "...", cmd /c "...", powershell -Command "...")
    if (depth < 3) {
      for (const w of seg) {
        if (/\s/.test(w) && /\b(rm|rimraf|Remove-Item|ri|rd|rmdir|del|find|git|wsl|robocopy)\b/i.test(w)) {
          const r = reason(w, depth + 1);
          if (r) return r;
        }
      }
    }
    const verb0 = base(seg[0]);
    if (['cd', 'pushd', 'set-location', 'sl'].includes(verb0)) {
      const to = seg.slice(1).find((w) => !w.startsWith('-') && w.toLowerCase() !== '/d');
      movedBroad = to && isBroad(to) ? to : '';
    }
    for (let i = 0; i < seg.length; i++) {
      const verb = base(seg[i]);
      const before = i ? base(seg[i - 1]) : '';
      const rest = seg.slice(i + 1);
      if (verb === 'wsl' && rest.some((w) => w === '--unregister')) return 'wsl --unregister destroys a WSL disk';
      if (verb === 'git' && rest.includes('clean') && rest.some((w) => /^-[a-z]*x/i.test(w))) return 'git clean -x removes everything git does not track, the WSL disk folder included';
      if (verb === 'robocopy' && rest.some((w) => /^\/(mir|purge)$/i.test(w))) {
        const paths = rest.filter((w) => !/^\/[a-z]+(:.*)?$/i.test(w));
        if (paths[1] && isBroad(paths[1])) return `robocopy /MIR or /PURGE into ${paths[1]}`;
        continue;
      }
      if (verb === 'find' && (rest.includes('-delete') || /-exec(dir)?\s+rm\b/.test(rest.join(' ')))) {
        const starts = [];
        for (const w of rest) { if (w.startsWith('-') || w === '!') break; starts.push(w); }
        const bad = starts.find((w) => isBroad(w)) ?? (movedBroad && (!starts.length || starts.includes('.')) ? movedBroad : undefined);
        if (bad) return `find ... -delete over ${bad}`;
        continue;
      }
      if (!['rm', 'rimraf', 'remove-item', 'ri', 'rd', 'rmdir', 'del', 'erase'].includes(verb)) continue;
      if (['git', 'docker', 'podman', 'npm', 'pnpm', 'yarn', 'conda', 'pip'].includes(before)) continue;
      const recursive = verb === 'rimraf'
        || rest.some((w) => /^-[a-zA-Z]*[rR][a-zA-Z]*$/.test(w) && w.length <= 6)
        || rest.some((w) => /^(--recursive|-r(e(c(u(r(s(e)?)?)?)?)?)?(:\$true)?)$/i.test(w))
        || (['rd', 'rmdir', 'del', 'erase'].includes(verb) && rest.some((w) => /^\/s$/i.test(w)));
      if (!recursive) continue;
      deletes = true;
      const cmdStyle = ['rd', 'rmdir', 'del', 'erase'].includes(verb) && rest.some((w) => /^\/[sqf]$/i.test(w));
      const targets = [];
      for (let k = 0; k < rest.length; k++) {
        const w = rest[k];
        if (/^-(erroraction|ea|include|exclude|filter|warningaction)$/i.test(w)) { k++; continue; }
        if (w.startsWith('-') || /^\d?>/.test(w) || (cmdStyle && /^\/[a-z]$/i.test(w))) continue;
        targets.push(...w.split(',').filter(Boolean));
      }
      for (const t of targets) {
        if (isBroad(t)) return `recursive delete of ${t}`;
        if (isLooseGlob(t)) return `recursive delete over the pattern ${t} (it can expand to a drive such as "C:/"; write ./name)`;
        if (cmdStyle && /^\\+$/.test(t)) return `recursive delete of ${t}`;
        if (movedBroad && !/^(\/|[a-z]:|~|\$)/i.test(norm(t))) return `recursive delete of ${t} after changing into ${movedBroad}`;
      }
    }
  }
  // Get-ChildItem <drive> -Recurse | Remove-Item
  const piped = /\b(Get-ChildItem|gci|dir|ls)\b([^|\n]*)\|[^\n]*\b(Remove-Item|ri|rm|del)\b/i.exec(command);
  if (piped) {
    const bad = (segments(piped[2])[0] ?? []).find((w) => !w.startsWith('-') && isBroad(w));
    if (bad) return `listing of ${bad} piped into a delete`;
  }
  // for d in */; do rm -rf "$d"
  if (deletes && /\bfor\s+\w+\s+in\b[^;\n]*?\s(?!\.\/)[^\s/]*\*[^\s/]*\//.test(command)) return 'a loop over a pattern like */ that deletes (it can yield "C:/"; write ./*/)';
  return null;
}

const HOOK_MATCHER = 'Bash|PowerShell|Monitor|mcp__.*__(start_process|interact_with_process|run_in_terminal)';

function install() {
  const dir = path.join(os.homedir(), '.claude');
  const file = path.join(dir, 'settings.json');
  const settings = fs.existsSync(file) ? JSON.parse(fs.readFileSync(file, 'utf8')) : {};
  const command = `node "${fileURLToPath(import.meta.url).replace(/\\/g, '/')}"`;
  settings.hooks ??= {};
  settings.hooks.PreToolUse ??= [];
  if (JSON.stringify(settings.hooks.PreToolUse).includes('guard-delete.mjs')) { console.log(`already in ${file}`); return; }
  settings.hooks.PreToolUse.push({ matcher: HOOK_MATCHER, hooks: [{ type: 'command', command }] });
  if (fs.existsSync(file)) fs.copyFileSync(file, `${file}.before-guard`);
  fs.writeFileSync(file, `${JSON.stringify(settings, null, 2)}\n`);
  console.log(`guard added to ${file}. Restart open Claude chats so that they load it.`);
}

const direct = process.argv[1] && path.resolve(process.argv[1]).toLowerCase() === fileURLToPath(import.meta.url).toLowerCase();
if (direct && process.argv[2] === '--install') {
  install();
} else if (direct) {
  let why = null;
  try {
    const call = JSON.parse(fs.readFileSync(0, 'utf8'));
    why = reason(call.tool_input?.command ?? call.tool_input?.input ?? '');
  } catch (e) {
    console.error(`delete guard could not read the call: ${e.message}`);
    process.exit(1);
  }
  if (why) {
    console.error(`Refused by the delete guard: ${why}. Delete only folders named in full inside your project, or ask the user. Do not rewrite the command to get around this guard.`);
    process.exit(2);
  }
}
