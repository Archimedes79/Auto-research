// The cases are strings here only. Nothing in this file runs them. Run: node guard_test.mjs
import { reason } from './guard-delete.mjs';

const BLOCK = [
  `cd /d/Daten/some-project && rm -rf C*/ 2>/dev/null; git status --short | grep '??' | head -3; git add -A && git commit -q -m "x" && git push -u origin b`,
  `rm -rf C:/`, `rm -rf "C:/"*`, `rm -rf C:`, `rm -fr /c/`, `rm -rf /`, `rm -rf /*`, `rm -r -f /mnt/c`, `sudo rm -rf /mnt/d/*`,
  `rm -rf ~`, `rm -rf "$HOME"/*`, `rm -rf "$DIR/"*`, `rm -rf \${OUT}/`, `rm -rf */`, `rm -rf *`, `cd /c && rm -rf Users`,
  `for d in */; do rm -rf "$d"; done`, `find / -name '*.tmp' -delete`, `find /mnt/c -delete`,
  `wsl -d Ubuntu-22.04 -- bash -c "rm -rf /mnt/c/Auto-research"`, `rm -rf /c/Auto-research`,
  `Remove-Item -Recurse -Force C:\\`, `Remove-Item C:\\* -Recurse -Force`, `Remove-Item -LiteralPath "C:\\Users\\someone" -Recurse`,
  `ri $env:USERPROFILE -r -fo`, `Get-ChildItem C:\\ -Force | Remove-Item -Recurse -Force`, `cmd /c "rmdir /s /q C:\\"`, `rd /s /q \\`,
  `Remove-Item $env:USERPROFILE\\ -Recurse -Force`, `git clean -fdx`, `wsl --unregister Ubuntu-22.04`, `robocopy D:\\empty C:\\ /MIR`, `cd D:\\; Remove-Item -Recurse -Force Daten`,
];

const PASS = [
  `rm -rf build dist`, `rm -rf ./C:`, `rm -rf ./C*/`, `rm -rf node_modules/.cache`, `rm -f temp/x.log`, `rm -rf /tmp/pid_plain && cp -r a /tmp/pid_plain`,
  `rm -rf "$runtime/build" "$runtime/install"`, `rm -rf /root/.tool/projects`, `rm -rf /d/Daten/some-project/dist`,
  `git rm -r old_folder`, `docker rm -f box`, `git status && ls -la /c/`, `grep -rn "delete" src`, `find . -name '*.pyc' -delete`,
  `Remove-Item -LiteralPath D:\\Auto-research\\runs\\x\\y -Recurse -Force`, `Remove-Item temp\\a.txt -Force`, `rmdir temp/empty`,
  `git clean -fd src`, `cmd /c "rmdir /s /q build"`, `python3 -m research clean lane_center`, `rm -rf temp/*.tmp`,
];

let bad = 0;
for (const c of BLOCK) if (!reason(c)) { bad++; console.log('MISSED  ', c); }
for (const c of PASS) { const r = reason(c); if (r) { bad++; console.log('WRONGLY ', c, ' <- ', r); } }
console.log(`${BLOCK.length} to refuse, ${PASS.length} to allow, ${bad} wrong`);
process.exit(bad ? 1 : 0);
