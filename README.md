# docs.hybridizer.io

The Hybridizer documentation site, built with Docusaurus and deployed to GitHub
Pages by `.github/workflows/deploy.yml` on every push to `master`.

```bash
npm ci
bash scripts/fetch-python-docs.sh   # the Hybridizer Python pages, see below
npm start                           # or: npm run build && npm run serve
```

## Two sets of pages

| URL | Source | Published |
|---|---|---|
| `/` | `docs/` in this repository (C#) | On every push to `master` |
| `/python/` | `docs/site` in [hybridizer-python](https://github.com/hybridizer-io/hybridizer-python) | From its newest release tag |

The Python pages live beside the code they describe, so that a change and its
page land together, and the site shows them as they are at the newest release
tag `vX.Y.Z`: what PyPI installs. `scripts/fetch-python-docs.sh` puts them in
`python-docs/` (not committed). Their menu follows each page's
`sidebar_position`, and their "Edit this page" links go to that repository.

- **On a release**, hybridizer-python's release workflow sends a
  `repository_dispatch` (`python-release`, with the tag) once the version is
  on PyPI, and Deploy rebuilds the site with that tag.
- **By hand**: Actions > Deploy to GitHub Pages > Run workflow, with
  `python_ref` empty (newest release tag) or a tag, branch or commit.
- **To write Python pages** with a live preview, point the site at a checkout:
  `PYTHON_DOCS_PATH=../hybridizer-python/docs/site npm start`.

Link from a C# page to a Python one as `/python/overview`; the build refuses
broken links on either side.
