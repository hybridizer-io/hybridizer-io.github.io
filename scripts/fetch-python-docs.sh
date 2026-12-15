#!/usr/bin/env bash
# Puts the Hybridizer Python documentation in python-docs/, as it is in
# hybridizer-io/hybridizer-python (docs/site) at a release tag, for the
# "python" docs instance of docusaurus.config.js (/python/...).
#
#   scripts/fetch-python-docs.sh           the newest release tag vX.Y.Z that has docs/site
#   scripts/fetch-python-docs.sh v7.1.0    that tag (or a branch, or a commit)
#   PYTHON_DOCS_REF=v7.1.0 scripts/fetch-python-docs.sh
#
# The newest tag, not main: the site shows what PyPI installs, and a page
# written for a feature not released yet goes online with that release.
# To write pages, skip this script: PYTHON_DOCS_PATH=../hybridizer-python/docs/site npm start
set -euo pipefail

REPO=${PYTHON_DOCS_REPO:-https://github.com/hybridizer-io/hybridizer-python.git}
DEST=python-docs
ref=${1:-${PYTHON_DOCS_REF:-}}

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
git -C "$work" init -q
git -C "$work" remote add origin "$REPO"

# Fetches $1 alone, shallow; true when it has docs/site.
fetch() {
    git -C "$work" fetch -q --depth 1 origin "$1" 2>/dev/null &&
        git -C "$work" cat-file -e FETCH_HEAD:docs/site 2>/dev/null
}

if [ -n "$ref" ]; then
    if ! fetch "$ref"; then
        echo "error: $REPO has no docs/site at $ref" >&2
        exit 1
    fi
else
    for tag in $(git -C "$work" ls-remote --tags --refs --sort=-v:refname origin 'v*' |
                 sed 's#.*refs/tags/##' | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$'); do
        if fetch "refs/tags/$tag"; then
            ref=$tag
            break
        fi
    done
    if [ -z "$ref" ]; then
        echo "error: no release tag of $REPO has docs/site yet." >&2
        echo "Name a ref (scripts/fetch-python-docs.sh main) to build from an unreleased one." >&2
        exit 1
    fi
fi

rm -rf "$DEST"
mkdir -p "$DEST"
git -C "$work" archive FETCH_HEAD:docs/site | tar -x -C "$DEST"
echo "python-docs: docs/site of $REPO at $ref ($(git -C "$work" rev-parse --short FETCH_HEAD))"
