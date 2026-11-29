# shellcheck shell=bash
# Stale Playwright temp directories in the browser scratch root (bash 3.2 compatible).
#
# A Chromium that crashes (or is SIGKILLed with its driver) leaves its throwaway profile,
# playwright_chromiumdev_profile-XXXXXX, behind. Chromium's SingletonCookie/SingletonLock/
# SingletonSocket links in it dangle by design. Until Q10d the profiles lived below TMPDIR, where
# mi_links_inside (volume-guard.sh) refuses any dangling link, so one such profile stopped every
# LaunchAgent from starting (incident 2026-11-20..22), and with Q10c a live one did too (incident
# 2026-11-23/24). Since Q10d all browser scratch lives in its own root, MI_DATA_ROOT/browser-tmp,
# which only the services that launch a browser (collect-web, collect-rss, collect-telegram,
# collect-disclosures, session-probes, workers) sweep and check (mi_contained_browser_tmp in
# volume-guard.sh: Chromium's own singleton links may dangle there, exactly as Chromium makes them
# in a run directory). This sweep only keeps that root tidy; mi-service also runs it on the old
# location, TMPDIR/browser, for the leftovers of a version before Q10d. That is a tidy-up too: the
# TMPDIR scan (mi_contained_caches) leaves the old location out for every service, so a profile a
# browser of the old version still has there, open or just killed, stops none of them.
#
# Its allowlist is exactly two name patterns: playwright_chromiumdev_profile-* and
# playwright-artifacts-*. Each browser run (src/mi/collectors/browser.py, RunScratch) gives its
# driver and its Chromium a private temporary directory named as an artifacts directory,
# playwright-artifacts-mi-<pid>-<random>, so the profile and the singleton socket in it are swept
# together with it after a hard kill. Any other directory is left alone, however old, and a
# dangling link in it is refused by the containment guard like anywhere else.
#
# Requires volume-guard.sh (mi_path_inside, mi_physical) to be sourced first.

# mi_browser_tmp_in_use DIR [SCAN]
#   Succeeds when something may still use DIR: a process whose command line names it (Chromium's
#   --user-data-dir), or any process holding a file open below SCAN (lsof; SCAN is DIR unless
#   given: the sweep names the same directory relative to the directory it has entered). Fails
#   closed: an unreadable process table, no lsof, or an lsof scan that did not finish cleanly (a
#   status other than 0/1, or anything on stderr, a warning included: it may have missed a
#   holder) counts as "in use".
mi_browser_tmp_in_use() {
  local dir=$1 scan=${2:-$1} procs out errors="" rc line
  procs=$(ps -axww -o command= 2>/dev/null) || return 0
  # The path travels in the environment, so no process of this check carries it in its argv.
  if printf '%s\n' "$procs" | MI_SWEEP_DIR=$dir awk 'index($0, ENVIRON["MI_SWEEP_DIR"]) { found = 1 } END { exit !found }'; then
    return 0
  fi
  command -v lsof >/dev/null 2>&1 || return 0
  # lsof skips a subtree it cannot open or stat and still ends "nothing open" (status 1, no
  # output): only a warning says the scan was incomplete. -t (pids only) also selects -w, which
  # silences warnings, so +w turns them back on. lsof applies its options in order and scans a
  # +D tree as soon as it reads +D, so +w must come after -t and before +D.
  # stdout (holder pids, one per line) and stderr share one capture; the status comes last.
  out=$(lsof -t +w +D "$scan" 2>&1; echo "status=$?") || return 0
  rc=${out##*status=}
  out=${out%status=*}
  while IFS= read -r line; do
    case $line in
      "") ;;
      *[!0-9]*) [[ -z $errors ]] && errors=$line ;;
      *) return 0 ;; # a holder
    esac
  done < <(printf '%s\n' "$out")
  if [[ $rc != 0 && $rc != 1 ]] || [[ -n $errors ]]; then
    MI_BROWSER_TMP_WHY="lsof could not verify it (status $rc${errors:+: ${errors:0:200}})"
    return 0
  fi
  return 1
}

# mi_sweep_browser_tmp ROOT BASE
#   Removes every playwright_chromiumdev_profile-* and playwright-artifacts-* directory directly
#   below BASE (the browser scratch root MI_DATA_ROOT/browser-tmp, or the old TMPDIR/browser),
#   and nothing else, that is older than MI_BROWSER_TMP_GRACE_MINUTES (default 10) and not in
#   use (mi_browser_tmp_in_use), and logs each removal on stdout. A browser run's private
#   directory (playwright-artifacts-mi-*, holding its profile and Chromium's singleton socket)
#   is one of these and is removed with its contents. Only real directories qualify:
#   find does not follow symlinks, so a look-alike link is neither entered nor removed, and rm
#   never follows a link inside the tree it removes. A BASE that is a symlink, or does not
#   resolve inside ROOT, is left alone (the containment guard judges it). Always succeeds.
#
#   The sweep enters BASE once, checks that the directory it is in is the one it checked (the
#   same physical path, inside ROOT), and from then on names every candidate relative to it: the
#   listing, the lsof scan and the removal all resolve against that directory itself, not against
#   the path. So replacing BASE or anything above it by a symlink while the sweep runs (lsof can
#   take seconds) cannot point a removal at a same-named directory anywhere else.
mi_sweep_browser_tmp() {
  local root=$1 base=$2 grace=${MI_BROWSER_TMP_GRACE_MINUTES:-10} real_root real_base
  MI_BROWSER_TMP_WHY=""
  case $grace in "" | *[!0-9]*) grace=10 ;; esac
  [[ -d $base && ! -L $base ]] || return 0
  mi_path_inside "$root" "$base" >/dev/null || return 0
  real_root=$(mi_physical "$root") || return 0
  real_base=$(mi_physical "$base") || return 0
  case $real_base/ in "$real_root"/?*) ;; *) return 0 ;; esac
  (
    cd -P -- "$base" 2>/dev/null || exit 0
    # The directory just checked, inside ROOT, and no other: had BASE been swapped since, the
    # sweep would be somewhere else.
    if [[ $(pwd -P) != "$real_base" ]]; then
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) mi-service: not sweeping $base (it changed while it was checked)"
      exit 0
    fi
    while IFS= read -r -d '' entry; do
      name=${entry#./}
      dir="$base/$name" # for the log and for the command-line check only
      if mi_browser_tmp_in_use "$dir" "./$name"; then
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) mi-service: keeping browser temp dir $dir (${MI_BROWSER_TMP_WHY:-in use or unverifiable})"
        MI_BROWSER_TMP_WHY=""
        continue
      fi
      # Still a real, stale directory here? (It was listed before the in-use checks ran.)
      if [[ -L ./$name || -z $(find -P "./$name" -maxdepth 0 -type d -mmin "+$grace" 2>/dev/null) ]]; then
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) mi-service: keeping browser temp dir $dir (it changed while it was checked)"
        continue
      fi
      if rm -rf -- "./$name" 2>/dev/null && [[ ! -e ./$name && ! -L ./$name ]]; then
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) mi-service: removed stale browser temp dir $dir (older than ${grace} min)"
      else
        echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) mi-service: could not remove stale browser temp dir $dir"
      fi
    done < <(find -P . -mindepth 1 -maxdepth 1 -type d \
      \( -name 'playwright_chromiumdev_profile-*' -o -name 'playwright-artifacts-*' \) \
      -mmin "+$grace" -print0 2>/dev/null)
  ) || true
  return 0
}
