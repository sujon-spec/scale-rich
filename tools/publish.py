#!/usr/bin/env python3
"""
Publish the repository and pick up the Zenodo DOI.

Two steps in here need your identity and cannot be automated from this side:
signing in to GitHub, and switching the repository on in Zenodo. Everything
either side of those is here.

    python tools/publish.py push      create the public repo and push
    python tools/publish.py release   tag v1.0.0 and publish the release
    python tools/publish.py doi       find the minted DOI and write it in

Order matters. Zenodo only archives releases created *after* the repository
is switched on, so the sequence is: push, switch on in Zenodo, release, doi.
"""
import json
import os
import re
import subprocess
import sys
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SLUG = "sujon-spec/scale-rich"
TAG = "v1.0.0"


def run(cmd, **kw):
    print("   $ " + " ".join(cmd))
    return subprocess.run(cmd, cwd=ROOT, text=True, **kw)


def need_auth():
    p = subprocess.run(["gh", "auth", "status"], cwd=ROOT, text=True,
                       capture_output=True)
    if p.returncode != 0 or "invalid" in (p.stdout + p.stderr).lower():
        print("GitHub credentials are not usable. Run this first, then retry:\n")
        print("    gh auth login -h github.com\n")
        return True
    return False


def cmd_push():
    if need_auth():
        return 1
    if subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=ROOT).returncode:
        print("working tree is dirty; commit first")
        return 1
    print("creating %s and pushing" % SLUG)
    r = run(["gh", "repo", "create", SLUG, "--public", "--source=.",
             "--remote=origin", "--push"])
    if r.returncode:
        # the repo may already exist, in which case just push
        r = run(["git", "push", "-u", "origin", "main"])
    if r.returncode:
        return r.returncode
    print("\npushed. Now, before making the release:")
    print("  1. zenodo.org -> log in with GitHub")
    print("  2. Settings -> GitHub -> switch %s on" % SLUG)
    print("  3. python tools/publish.py release")
    return 0


def cmd_release():
    if need_auth():
        return 1
    notes = ("Code, verification suites and raw per-specimen records as "
             "submitted. 1833 specimens in the main campaign, 65 paired "
             "cross-check specimens, 140 matched beam pairs.")
    r = run(["gh", "release", "create", TAG, "--title",
             "%s \u2014 submission snapshot" % TAG, "--notes", notes])
    if r.returncode:
        return r.returncode
    print("\nreleased. Zenodo usually mints the DOI within a minute or two.")
    print("Then: python tools/publish.py doi")
    return 0


def find_doi():
    """Zenodo's search API is public, so the DOI can be collected without a
    token. A GitHub-archived record carries the repository in its related
    identifiers, which is what we match on rather than trusting the title."""
    url = ("https://zenodo.org/api/records?q=%22" + SLUG.replace("/", "%2F")
           + "%22&size=20&sort=mostrecent")
    req = urllib.request.Request(url, headers={"User-Agent": "zenodo-doi-check/1.0",
                                               "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=45) as fh:
            data = json.load(fh)
    except urllib.error.URLError as exc:
        print("could not reach Zenodo: %s" % exc)
        return None
    for hit in data.get("hits", {}).get("hits", []):
        md = hit.get("metadata", {})
        blob = json.dumps(md)
        if SLUG in blob and md.get("doi"):
            return md["doi"], md.get("title", "")
    return None


def cmd_doi():
    found = find_doi()
    if not found:
        print("no Zenodo record mentioning %s yet." % SLUG)
        print("If the release is fresh, give it a minute and run this again.")
        return 1
    doi, title = found
    print("found DOI %s\n  title: %s" % (doi, title[:80]))

    tex = os.path.join(ROOT, "overleaf", "main.tex")
    s = open(tex, encoding="utf-8").read()
    if "[Zenodo DOI]" not in s:
        print("main.tex no longer holds the placeholder; leaving it alone")
    else:
        s = re.sub(r"% ADD the Zenodo DOI[^\n]*\n% repository is public[^\n]*\n",
                   "", s)
        s = s.replace("\\texttt{[Zenodo DOI]}",
                      "\\doi{%s}" % doi if "\\doi" in s else
                      "\\url{https://doi.org/%s}" % doi)
        open(tex, "w", encoding="utf-8").write(s)
        print("  wrote the DOI into overleaf/main.tex")

    cff = os.path.join(ROOT, "CITATION.cff")
    c = open(cff, encoding="utf-8").read()
    if "\ndoi:" not in c:
        c = c.replace("license: MIT", "license: MIT\ndoi: %s" % doi)
        open(cff, "w", encoding="utf-8").write(c)
        print("  added the DOI to CITATION.cff")

    print("\nNow rebuild and repackage:")
    print("    cd overleaf && pdflatex main && bibtex main "
          "&& pdflatex main && pdflatex main && python build_package.py")
    return 0


if __name__ == "__main__":
    cmds = {"push": cmd_push, "release": cmd_release, "doi": cmd_doi}
    if len(sys.argv) != 2 or sys.argv[1] not in cmds:
        print(__doc__)
        sys.exit(2)
    sys.exit(cmds[sys.argv[1]]())
