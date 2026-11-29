# shellcheck shell=bash
# Mount guard shared by the ops scripts (bash 3.2 compatible: macOS /bin/bash).
#
# mi_guard_volume VOLUME ROOT
#   Succeeds only when ROOT is a directory strictly inside the mount point VOLUME, holds the
#   regular marker file .mi-data-root, and VOLUME is mounted APFS on an external device,
#   outside the boot container, with ownership enabled (no `noowners` mount option,
#   "Owners: Enabled"). An unmounted /Volumes/<name> directory lives on the boot disk, so it
#   fails: nothing is ever written through a missing mount. On a `noowners` volume every file
#   counts as owned by whoever accesses it, so the 0700/0600 modes of PGDATA, dumps and exports
#   would not keep other local users out; it is refused. Prints the reason and returns 1 on
#   refusal.
#
# The mount table is read with `df -P` and `mount`, device information with `diskutil` and
# `plutil`, and symlinks are listed and resolved with `find` and `realpath` (/bin/realpath,
# macOS 13 and later), all from $PATH (the rendered environment sets PATH to system directories).

mi_guard_volume() {
  local vol=$1 root=$2 marker mp line info boot internal owners container boot_container reported_mp
  case $vol in
    "" | / | */) echo "refused: volume ${vol:-<empty>} is not a mount point path"; return 1 ;;
  esac
  case $root in
    "$vol"/?*) ;;
    *) echo "refused: $root is not inside the volume $vol"; return 1 ;;
  esac
  if [[ ! -d $root ]]; then
    echo "refused: $root does not exist (is $vol mounted?)"
    return 1
  fi
  marker="$root/.mi-data-root"
  if [[ -L $marker || ! -f $marker ]]; then
    echo "refused: marker $marker is missing (is $vol mounted?)"
    return 1
  fi
  # The file system that actually holds ROOT must be mounted exactly at VOLUME.
  mp=$(df -P "$root" 2>/dev/null | awk 'NR == 2 { print $NF }') || mp=""
  if [[ $mp != "$vol" ]]; then
    echo "refused: $root is on ${mp:-<unknown>}, not on the volume $vol (not mounted?)"
    return 1
  fi
  line=$(mount | grep -F " on $vol (" | head -n 1) || line=""
  case $line in
    *" on $vol (apfs,"* | *" on $vol (apfs)"*) ;;
    "") echo "refused: $vol is not in the mount table"; return 1 ;;
    *) echo "refused: $vol is not an APFS volume ($line)"; return 1 ;;
  esac
  case "${line#* on "$vol" (}" in
    *noowners*)
      echo "refused: $vol ignores ownership (noowners); enable ownership on it first: sudo diskutil enableOwnership $vol (docs/ops.md)"
      return 1
      ;;
  esac
  # A mounted APFS volume can still live on the internal disk (including a separate volume
  # in the boot container). Require affirmative device evidence, not just a mount path.
  if ! info=$(diskutil info -plist "$vol" 2>/dev/null) ||
     ! boot=$(diskutil info -plist / 2>/dev/null); then
    echo "refused: cannot identify $vol and the boot volume with diskutil"
    return 1
  fi
  reported_mp=$(plutil -extract MountPoint raw -expect string -o - - <<<"$info" 2>/dev/null) || reported_mp=""
  if [[ $reported_mp != "$vol" ]]; then
    echo "refused: diskutil does not confirm the mount point $vol"
    return 1
  fi
  owners=$(plutil -extract GlobalPermissionsEnabled raw -expect bool -o - - <<<"$info" 2>/dev/null) || owners=""
  if [[ $owners == false ]]; then
    echo "refused: $vol ignores ownership (noowners); enable ownership on it first: sudo diskutil enableOwnership $vol (docs/ops.md)"
    return 1
  fi
  if [[ ! -O $root ]]; then
    echo "refused: $root is not owned by $(id -un); enable ownership and fix owner: sudo diskutil enableOwnership $vol && sudo chown -R $(id -un):$(id -gn) $root (docs/ops.md)"
    return 1
  fi
  internal=$(plutil -extract Internal raw -expect bool -o - - <<<"$info" 2>/dev/null) || internal=""
  if [[ $internal != false ]]; then
    echo "refused: $vol is not an external volume"
    return 1
  fi
  container=$(plutil -extract APFSContainerReference raw -expect string -o - - <<<"$info" 2>/dev/null) || container=""
  boot_container=$(plutil -extract APFSContainerReference raw -expect string -o - - <<<"$boot" 2>/dev/null) || boot_container=""
  if [[ -z $container || -z $boot_container ]]; then
    echo "refused: cannot identify the APFS containers of $vol and the boot volume"
    return 1
  fi
  if [[ $container == "$boot_container" ]]; then
    echo "refused: $vol shares the boot volume's APFS container"
    return 1
  fi
  return 0
}

# mi_guard_both: both MI volumes from the rendered environment.
mi_guard_both() {
  mi_guard_volume "${MI_DATA_VOLUME:?}" "${MI_DATA_ROOT:?}" &&
    mi_guard_volume "${MI_PG_VOLUME:?}" "${MI_PG_ROOT:?}"
}

# Containment of paths written beneath a guarded root. A root that passed mi_guard_volume can
# still hold a symlink (logs/, run/, pg/, ...) that points off the volume, so every directory
# or file a script writes is checked by its physical path, with every symlink resolved.

# mi_physical DIR: the physical path of the existing directory DIR.
mi_physical() {
  (cd -P -- "$1" 2>/dev/null && pwd -P)
}

# mi_path_inside ROOT PATH
#   Succeeds when PATH is lexically below ROOT, has no "." or ".." components, and its deepest
#   existing ancestor (PATH itself if it exists) resolves physically inside ROOT. Nothing is
#   created. A dangling symlink on the way is refused (mkdir -p would create its target), and
#   so is PATH itself when it is a symlink to a file.
mi_path_inside() {
  local root=$1 path=$2 real_root probe real
  case $path/ in
    */./* | */../* | *//*) echo "refused: $path is not a normalised path"; return 1 ;;
  esac
  case $path in
    "$root"/?*) ;;
    *) echo "refused: $path is not inside $root"; return 1 ;;
  esac
  if ! real_root=$(mi_physical "$root"); then
    echo "refused: $root is not a directory"
    return 1
  fi
  probe=$path
  while [[ ! -e $probe ]]; do
    if [[ -L $probe ]]; then
      echo "refused: $probe is a dangling symlink"
      return 1
    fi
    probe=${probe%/*}
  done
  if [[ ! -d $probe ]]; then
    if [[ $probe != "$path" ]]; then
      echo "refused: $probe is not a directory"
      return 1
    fi
    if [[ -L $path ]]; then
      echo "refused: $path is a symlink"
      return 1
    fi
    probe=${path%/*} # an existing file: check the directory that holds it
  fi
  if ! real=$(mi_physical "$probe"); then
    echo "refused: $probe is not a directory"
    return 1
  fi
  case $real/ in
    "$real_root"/*) ;;
    *) echo "refused: $probe resolves to $real, outside $root"; return 1 ;;
  esac
  return 0
}

# mi_contained_dir ROOT DIR
#   mkdir -p DIR, but only after mi_path_inside ROOT DIR, and checked again once it exists.
mi_contained_dir() {
  local root=$1 dir=$2 real_root real
  mi_path_inside "$root" "$dir" || return 1
  if ! mkdir -p -- "$dir" 2>/dev/null; then
    echo "refused: cannot create $dir"
    return 1
  fi
  real_root=$(mi_physical "$root") || return 1
  if ! real=$(mi_physical "$dir"); then
    echo "refused: $dir is not a directory"
    return 1
  fi
  case $real/ in
    "$real_root"/*) ;;
    *) echo "refused: $dir resolves to $real, outside $root"; return 1 ;;
  esac
  return 0
}

# mi_contained_file ROOT FILE
#   The directory of FILE exists inside ROOT (mi_contained_dir), and FILE is absent or a
#   regular file, never a symlink.
mi_contained_file() {
  local root=$1 file=$2
  mi_contained_dir "$root" "${file%/*}" || return 1
  if [[ -L $file ]]; then
    echo "refused: $file is a symlink"
    return 1
  fi
  if [[ -e $file && ! -f $file ]]; then
    echo "refused: $file is not a regular file"
    return 1
  fi
  return 0
}

# mi_links_inside ROOT DIR [browser]
#   Every symlink reachable below the existing directory DIR resolves inside ROOT: each one in
#   DIR's tree, and, wherever one leads to a directory, each one in that directory's tree, and
#   so on. find lists them without following any; realpath(1) resolves each completely, so a
#   chain of links counts by its final target. A link that leads outside ROOT is refused, and
#   so is a dangling one (a write through it would create its target, wherever that is) or a
#   loop, and a tree that cannot be read completely. Resolved names holding newlines are
#   refused before collecting the line-delimited output, so a single directory target cannot
#   masquerade as several other directories and hide links below its actual target.
#
#   browser (optional): ROOT is the browser scratch root (mi_contained_browser_tmp). There, and
#   only there, Chromium's own process-singleton links may dangle, exactly where and as Chromium
#   makes them in a browser run's directory (by_design below); anywhere else, and for any other
#   name or target, a dangling link is refused as before, and one of those links that does
#   resolve must resolve inside ROOT like every other.
#
#   tmpdir (optional): DIR is TMPDIR (mi_contained_caches). Its own directory browser, when that
#   is a real directory, is left out of the scan, unread: TMPDIR/browser was every browser's
#   scratch before Q10d, where a browser of the old version keeps its profile while it is open
#   (or after a restart killed it), with Chromium's singleton links dangling by design or naming
#   a socket on the internal disk (/var/folders). Nothing writes there any more (browser scratch
#   is MI_DATA_ROOT/browser-tmp), so no write can be redirected through what is in it, and an old
#   browser must not stop a service from starting while the fleet is upgraded. find runs in DIR
#   and names that directory ./browser, a fixed relative path, never a pattern made of DIR's own
#   path. Everything else is scanned as before: a symlink called browser (judged like any link),
#   every other entry of DIR, a directory called browser anywhere deeper, every other cache
#   directory; and a link that leads into TMPDIR/browser makes the directory it leads to a scan
#   of its own, like any directory a link leads to.
mi_links_inside() {
  local root=$1 dir=$2 mode=${3:-} real_root browser="" old_browser="" scan out line problem covered i=0 j
  local -a scans
  if ! real_root=$(mi_physical "$root"); then
    echo "refused: $root is not a directory"
    return 1
  fi
  if ! scan=$(mi_physical "$dir"); then
    echo "refused: $dir is not a directory"
    return 1
  fi
  if [[ $mode == browser ]]; then
    browser=$real_root
  elif [[ $mode == tmpdir ]]; then
    old_browser=$scan/browser
  fi
  scans=("$scan")
  while ((i < ${#scans[@]})); do
    scan=${scans[i]}
    i=$((i + 1))
    # The single-quoted program is expanded by the child bash, never by this shell.
    # shellcheck disable=SC2016
    if ! out=$(
      if ((i == 1)) && [[ -n $old_browser ]]; then
        # TMPDIR itself: from inside it, the old browser directory is ./browser (listed, a real
        # directory never entered). The directory entered must be the one resolved above.
        if ! cd -P -- "$scan" 2>/dev/null || [[ $(pwd -P) != "$scan" ]]; then
          echo "cannot enter it to scan it: $scan"
          exit 1
        fi
        set -- . \( -path ./browser -type d -prune \) -o
      else
        set -- "$scan"
      fi
      find -P "$@" -type l -exec /bin/bash -c '
      newline=$1
      browser=$2
      shift 2
      run_re="^playwright-artifacts-mi-[0-9]+-[0-9a-f]{12}$"
      profile_re="^playwright_chromiumdev_profile-[A-Za-z0-9]+$"

      # target_of LINK: what LINK holds, verbatim (a sentinel keeps a trailing newline); fails
      # for an empty one and for one holding a newline.
      target_of() {
        local target
        target=$(readlink "$1" && printf ".") || return 1
        target=${target%.}
        target=${target%"$newline"}
        case $target in "" | *"$newline"*) return 1 ;; esac
        printf "%s" "$target"
      }

      # token TARGET DIR: TARGET is a bare token, what Chromium writes into these links (a
      # host-pid, a number, a version): a single path component, not . or .., that names no
      # entry of DIR, not even a link (a self-loop or a loop through two links is no token).
      # A write through such a link could only create that entry, in DIR itself.
      token() {
        case $1 in "" | . | .. | */*) return 1 ;; esac
        [[ ! -e $2/$1 && ! -L $2/$1 ]]
      }

      # by_design LINK: LINK is one of Chromium'"'"'s process-singleton links, dangling by design
      # while its browser runs or after it was killed, and lies exactly where Chromium makes it in
      # a browser run'"'"'s directory BROWSER/playwright-artifacts-mi-PID-HEX (BrowserClient'"'"'s
      # RunScratch makes it: the Playwright driver'"'"'s and its Chromium'"'"'s temporary directory,
      # TMPDIR and MAC_CHROMIUM_TMPDIR; no other directory name is accepted):
      # - in Chromium'"'"'s profile playwright_chromiumdev_profile-XXXXXX directly in that run
      #   directory: SingletonLock, SingletonCookie or RunningChromeVersion, a bare token
      #   (host-pid, a number, a version); or SingletonSocket, the absolute path of the socket in
      #   Chromium'"'"'s socket directory directly in the same run directory, where nothing is (a
      #   socket that is there resolves inside the root and is checked like any link);
      # - in that socket directory: its own SingletonCookie, the same kind of token. It is that
      #   directory when Chromium'"'"'s socket is there (running, or killed), or when a profile of the
      #   same run names its socket (Chromium links the socket before it binds it).
      # Every target lies in the run directory: none leaves the root. Anything else (another
      # place or name, a path where a token belongs, a target in another directory, a loop, a link
      # that resolves) is judged like every other link.
      by_design() {
        local link=$1 rel run rest entry name target dir sock profile
        rel=${link#"$browser"/}
        [[ $rel != "$link" ]] || return 1
        case $rel in
          */*/*/*) return 1 ;;
          */*/*) ;;
          *) return 1 ;;
        esac
        run=${rel%%/*}
        rest=${rel#*/}
        entry=${rest%%/*}
        name=${rest#*/}
        [[ $run =~ $run_re ]] || return 1
        target=$(target_of "$link") || return 1
        dir=${link%/*}
        if [[ $entry =~ $profile_re ]]; then
          case $name in
            SingletonLock | SingletonCookie | RunningChromeVersion)
              token "$target" "$dir"
              return
              ;;
            SingletonSocket)
              sock=${target#"$browser/$run/"}
              [[ $sock != "$target" ]] || return 1
              case $sock in
                */*/* | /*) return 1 ;;
                */SingletonSocket) ;;
                *) return 1 ;;
              esac
              sock=${sock%/SingletonSocket}
              case $sock in "" | . | ..) return 1 ;; esac
              [[ ! -L $browser/$run/$sock ]] || return 1
              [[ ! -e $browser/$run/$sock || -d $browser/$run/$sock ]] || return 1
              [[ ! -e $target && ! -L $target ]]
              return
              ;;
          esac
          return 1
        fi
        [[ $name == SingletonCookie ]] || return 1
        token "$target" "$dir" || return 1
        if [[ -S $dir/SingletonSocket && ! -L $dir/SingletonSocket ]]; then
          return 0
        fi
        for profile in "$browser/$run"/playwright_chromiumdev_profile-*; do
          [[ ${profile##*/} =~ $profile_re && -L $profile/SingletonSocket ]] || continue
          [[ $(target_of "$profile/SingletonSocket") == "$dir/SingletonSocket" ]] && return 0
        done
        return 1
      }

      for link do
        if [[ -n $browser ]] && by_design "$link"; then continue; fi
        # The sentinel preserves trailing newlines in the actual path. Remove only the
        # sentinel and realpath output delimiter before checking the path itself.
        resolved=$(realpath -- "$link" && printf ".") || exit 1
        resolved=${resolved%.}
        resolved=${resolved%"$newline"}
        case $resolved in
          *"$newline"*) echo "resolved symlink contains a newline: $link"; exit 1 ;;
        esac
        printf "%s\n" "$resolved"
      done
    ' _ $'\n' "$browser" {} + 2>&1
    ); then
      problem=""
      while IFS= read -r line; do
        case $line in /*) ;; *) problem=$line; break ;; esac # realpath:/find: error lines
      done < <(printf '%s\n' "$out")
      if ((i == 1)) && [[ -n $old_browser ]]; then
        problem=${problem/: .\//": $scan/"} # find ran in TMPDIR: name the path in full
      fi
      echo "refused: a symlink below $dir is dangling or loops, or $scan cannot be read" \
        "(${problem:-no error message})"
      return 1
    fi
    while IFS= read -r line; do
      [[ -z $line ]] && continue
      # Some realpath implementations accept a missing final component. It is still a
      # dangling link, even if the would-be target is inside ROOT; refuse it explicitly.
      if [[ ! -e $line ]]; then
        echo "refused: a symlink below $dir is dangling (target $line does not exist)"
        return 1
      fi
      case $line in
        "$real_root"/?*) ;;
        *) echo "refused: a symlink below $dir leads to $line, not inside $root"; return 1 ;;
      esac
      [[ -d $line ]] || continue
      covered=0 # a directory inside one already scanned has been checked with it
      for ((j = 0; j < ${#scans[@]}; j++)); do
        case $line/ in "${scans[j]}"/*) ;; *) continue ;; esac
        # except what the scan of TMPDIR left out: its old browser directory
        if ((j == 0)) && [[ -n $old_browser ]]; then
          case $line/ in "$old_browser"/*) continue ;; esac
        fi
        covered=1
        break
      done
      ((covered)) || scans+=("$line")
    done < <(printf '%s\n' "$out")
  done
  return 0
}

# mi_contained_caches
#   Every cache/temp directory named in MI_CACHE_VARS (set by the rendered env file) is created
#   with mi_contained_dir under MI_DATA_ROOT and checked by its physical path, so a symlinked
#   cache/ or cache/<name> cannot send a service's cache writes off the volume; then every
#   symlink below it must resolve inside MI_DATA_ROOT too (mi_links_inside), so neither can
#   $HF_HOME/hub, a model file or anything deeper. Refused when MI_CACHE_VARS or one of the
#   variables it names is missing. A symlink created after this check is not covered.
#
#   No browser scratch is part of this scan, so a collector's open browser cannot stop a service
#   from starting: since Q10d it lives in its own root, MI_DATA_ROOT/browser-tmp
#   (mi_contained_browser_tmp), not below TMPDIR, and the scan of TMPDIR leaves out the old
#   location, TMPDIR/browser, when it is a real directory (mi_links_inside's tmpdir mode): a
#   browser of the version before Q10d may still have its profile there while the fleet is
#   upgraded. Every other entry of TMPDIR, and every cache directory, is checked with no
#   exception at all.
mi_contained_caches() {
  local name dir
  if [[ -z ${MI_CACHE_VARS+set} ]]; then
    echo "refused: MI_CACHE_VARS is not set (render the environment file again)"
    return 1
  fi
  for name in "${MI_CACHE_VARS[@]}"; do
    case $name in
      "" | [0-9]* | *[!A-Za-z0-9_]*) echo "refused: invalid cache variable name '$name'"; return 1 ;;
    esac
    dir=${!name:-}
    if [[ -z $dir ]]; then
      echo "refused: cache variable $name is not set"
      return 1
    fi
    mi_contained_dir "${MI_DATA_ROOT:?}" "$dir" || return 1
    if [[ $name == TMPDIR ]]; then
      mi_links_inside "$MI_DATA_ROOT" "$dir" tmpdir || return 1
    else
      mi_links_inside "$MI_DATA_ROOT" "$dir" || return 1
    fi
  done
  return 0
}

# mi_browser_tmp: the browser scratch root, MI_DATA_ROOT/browser-tmp (BROWSER_ROOT_DIRNAME in
# src/mi/collectors/browser_guard.py).
mi_browser_tmp() {
  printf '%s\n' "${MI_DATA_ROOT:?}/browser-tmp"
}

# mi_contained_browser_tmp
#   The browser scratch root, MI_DATA_ROOT/browser-tmp: every browser run's directory (the
#   Playwright driver's and its Chromium's temporary directory: Chromium's profile, Playwright's
#   artifacts, Chromium's singleton socket), downloads, the browser slots and the launch
#   breaker's state (src/mi/collectors/browser.py, browser_guard.py). It is no cache directory
#   and not below TMPDIR, so mi_contained_caches never reads it: a service that launches no
#   browser (api, mcp, telegram, scheduler, backup, health-watch, ...) neither scans nor sweeps
#   it, and a collector's open browser cannot stop it starting. The services that can launch one
#   (collect-web, collect-rss, collect-telegram, collect-disclosures, session-probes, workers)
#   call this: the root must be a real directory (not a symlink) inside MI_DATA_ROOT by its
#   physical path (mi_contained_dir, which creates it), and it is a containment root of its own:
#   every symlink below it must resolve inside it (mi_links_inside), so none leaves it, dangles
#   or loops, except Chromium's own singleton links, exactly where and as Chromium makes them in a
#   browser run's directory (mi_links_inside's by_design): SingletonLock, SingletonCookie and
#   RunningChromeVersion in the run's profile, each a bare token naming nothing; SingletonSocket
#   there, naming the socket in Chromium's socket directory in the same run directory; and that
#   socket directory's own SingletonCookie. Any other dangling, looping or escaping link refuses.
mi_contained_browser_tmp() {
  local dir
  dir=$(mi_browser_tmp) || return 1
  if [[ -L $dir ]]; then
    echo "refused: $dir is a symlink (the browser scratch root must be a directory of its own)"
    return 1
  fi
  mi_contained_dir "${MI_DATA_ROOT:?}" "$dir" || return 1
  mi_links_inside "$dir" "$dir" browser
}
