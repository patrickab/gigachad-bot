# Fast-forwards a branch to a commit, taking a checkout of it along with its uncommitted changes.
# Arguments: $1 primary checkout, $2 branch, $3 merged name for the reflog, $4 new commit, $5 branch commit the caller read,
#   $6 exit code if the branch moved past $4, $7 exit code if uncommitted changes conflict (stdout: paths, NUL-separated)
# Prints the previous commit and where the branch is checked out: `primary`, `worktree` or `none`.

git -C "$1" merge-base --is-ancestor "refs/heads/$2" "$4" || { echo "$2 moved past the task's base" >&2; exit "$6"; }
list=$(git -C "$1" worktree list --porcelain) || exit
where=$(printf "%s\n" "$list" | awk -v ref="branch refs/heads/$2" \
  '/^worktree /{path=substr($0,10);n++} $0==ref{print (n==1?"primary":"worktree") " " path; exit}')
if test -n "$where"; then
  kind=${where%% *}
  dir=${where#* }
  before=$(git -C "$dir" rev-parse HEAD) && GIT_REFLOG_ACTION="merge $3" git -C "$dir" merge --ff-only --autostash "$4" >&2 || exit
  # A conflicting autostash still exits 0, leaving markers and the stash. Popped on the old commit it always applies.
  files=$(git -C "$dir" diff --name-only --diff-filter=U) || exit
  test -z "$files" && { echo "$before $kind"; exit; }
  git -C "$dir" diff --name-only --diff-filter=U -z && git -C "$dir" reset -q --hard "$before" >&2 && git -C "$dir" stash pop -q --index >&2 || {
    failed=$?
    echo "$2: checkout $dir could not be put back to $before. Its uncommitted changes are in git's stash (git stash list)." >&2
    exit "$failed"
  }
  echo "$2 not moved: its checkout $dir was reset to $before with its uncommitted changes restored, they conflict with $4 on" $files >&2
  exit "$7"
fi
git -C "$1" merge-base --is-ancestor "$5" "$4" || { echo "$4 does not descend from $5" >&2; exit 3; }
git -C "$1" update-ref -m "factory: merge $3" "refs/heads/$2" "$4" "$5" >&2 && echo "$5 none"
