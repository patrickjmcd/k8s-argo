"""Daily digest of what Renovate updated, sent to Home Assistant.

Renovate auto-merges most updates, many of them (patch/minor in k8s-argo) as
straight commits to main with no PR and no release notes. This collects the
last $LOOKBACK_HOURS of Renovate work:

  * Gitea ($GITEA_REPOS): Renovate's commits on the default branch, plus its
    merged PRs (whose bodies carry Renovate's release-notes section).
  * GitHub (repos owned by $GITHUB_OWNER): merged renovate[bot] PRs and its
    branch-automerged commits.

Repeat bumps of one dependency are grouped (Renovate itself often moves
several times a day). For a group without notes, it looks for GitHub releases
of the image's owner/repo. The digest is then written one of two ways:

  * With $ANTHROPIC_API_KEY set, Claude writes it, using web search for notable
    updates whose notes are still missing.
  * Without it (or if the Claude call fails), a plain digest: majors and minors
    under "Notable" with a few lines picked from their release notes by heading
    and keyword, patches in a one-line "Routine" list. A failed Claude call
    marks the headline and exits non-zero.

The result is POSTed to $HA_WEBHOOK_URL as {"count", "headline", "markdown",
"generated_at", "mode"}. The Home Assistant side is in docs/renovate-digest.md.
--dry-run prints the plain digest and posts nothing.
"""
import datetime as dt
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

import anthropic

DRY_RUN = "--dry-run" in sys.argv
LOOKBACK_HOURS = int(os.getenv("LOOKBACK_HOURS", "24"))
GITEA_URL = os.getenv("GITEA_URL", "http://gitea.gitea.svc.cluster.local:3000").rstrip("/")
GITEA_REPOS = [r for r in os.getenv("GITEA_REPOS", "patrickjmcd/k8s-argo").split(",") if r]
GITEA_TOKEN = os.getenv("GITEA_TOKEN")  # optional: the repos above are public
GITHUB_OWNER = os.getenv("GITHUB_OWNER", "patrickjmcd")
GITHUB_TOKEN = os.getenv("GITHUB_TOKEN")
# GitHub mirrors of Gitea repos carry the same commits; skip them there.
GITHUB_SKIP = {r.split("/")[-1] for r in GITEA_REPOS}
HA_WEBHOOK_URL = os.getenv("HA_WEBHOOK_URL")
# Haiku is plenty for summarizing release notes and costs a few cents a run;
# set MODEL=claude-sonnet-5-5 or claude-opus-5-5 for more judgment.
MODEL = os.getenv("MODEL", "claude-haiku-5-5")
IS_HAIKU = MODEL.startswith("claude-haiku")
# Dependencies listed under Routine in the plain digest whatever the bump
# (substring match): Renovate itself ships a minor most days.
ROUTINE_DEPS = [d for d in os.getenv("ROUTINE_DEPS", "renovatebot/renovate").split(",") if d]

SINCE = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=LOOKBACK_HOURS)
NOTES_PER_RELEASE = 3000
NOTES_PER_GROUP = 8000


def log(msg):
    print(msg, file=sys.stderr, flush=True)


def http(url, headers=None, data=None, accept="application/json"):
    req = urllib.request.Request(url, data=data, headers={"Accept": accept, **(headers or {})})
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = resp.read().decode()
        return json.loads(body) if accept.endswith("json") and body else body


def gitea(path, accept="application/json", **params):
    headers = {"Authorization": f"token {GITEA_TOKEN}"} if GITEA_TOKEN else {}
    return http(f"{GITEA_URL}/api/v1{path}?{urllib.parse.urlencode(params)}", headers,
                accept=accept)


def github(path, **params):
    headers = {"X-GitHub-Api-Version": "2022-11-28"}
    if GITHUB_TOKEN:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    url = f"https://api.github.com{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    return http(url, headers, accept="application/vnd.github+json")


def parse_time(s):
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00"))


def clean_title(title):
    # Squash merges append " (#12)"; drop it so a PR and its commit match.
    return re.sub(r"\s*\(#\d+\)$", "", title.strip())


def trim_pr_body(body):
    """Keep Renovate's update table and release notes, drop the boilerplate."""
    body = re.sub(r"<!--.*?-->", "", body or "", flags=re.S)
    body = body.split("### Configuration")[0]
    return body.replace("&#8203;", "").strip()[:NOTES_PER_GROUP]


def diff_summary(diff):
    lines = [l for l in diff.splitlines()
             if l[:1] in "+-" and not l.startswith(("+++", "---"))]
    return "\n".join(l.strip()[:200] for l in lines[:8])


def collect_gitea(repo):
    items = {}
    page = 1
    while True:
        commits = gitea(f"/repos/{repo}/commits", since=SINCE.isoformat(), limit=50, page=page,
                        stat="false", verification="false", files="false")
        for c in commits:
            author = c["commit"]["author"]
            if "renovate" not in (author["name"] + author["email"]).lower():
                continue
            title = clean_title(c["commit"]["message"].splitlines()[0])
            try:
                diff = diff_summary(gitea(f"/repos/{repo}/git/commits/{c['sha']}.diff", accept="text/plain"))
            except urllib.error.URLError as e:
                log(f"diff {repo}@{c['sha'][:8]}: {e}")
                diff = ""
            items[title] = {"repo": repo, "title": title, "when": author["date"],
                            "url": c["html_url"], "diff": diff, "notes": ""}
        if len(commits) < 50:
            break
        page += 1
    # Merged Renovate PRs: their bodies carry the release notes. A PR that sat
    # open for days has commits older than SINCE, so add it on its own too.
    for pr in gitea(f"/repos/{repo}/pulls", state="closed", sort="recentupdate", limit=50):
        if not pr.get("merged") or "renovate" not in pr["user"]["login"].lower():
            continue
        if parse_time(pr["merged_at"]) < SINCE:
            continue
        title = clean_title(pr["title"])
        item = items.setdefault(title, {"repo": repo, "title": title, "when": pr["merged_at"],
                                        "url": pr["html_url"], "diff": "", "notes": ""})
        item["notes"] = trim_pr_body(pr.get("body"))
        item["url"] = pr["html_url"]
    return list(items.values())


def collect_github():
    items = {}
    since = SINCE.strftime("%Y-%m-%dT%H:%M:%SZ")
    prs = github("/search/issues", per_page=100,
                 q=f"is:pr is:merged author:app/renovate user:{GITHUB_OWNER} merged:>={since}")
    for pr in prs["items"]:
        repo = pr["repository_url"].split("/repos/")[1]
        if repo.split("/")[1] in GITHUB_SKIP:
            continue
        title = clean_title(pr["title"])
        items[(repo, title)] = {"repo": repo, "title": title,
                                "when": pr["pull_request"]["merged_at"], "url": pr["html_url"],
                                "diff": "", "notes": trim_pr_body(pr.get("body"))}
    commits = github("/search/commits", per_page=100,
                     q=f"author:renovate[bot] user:{GITHUB_OWNER} committer-date:>={since}")
    for c in commits["items"]:
        repo = c["repository"]["full_name"]
        if repo.split("/")[1] in GITHUB_SKIP:
            continue
        title = clean_title(c["commit"]["message"].splitlines()[0])
        items.setdefault((repo, title), {"repo": repo, "title": title,
                                         "when": c["commit"]["committer"]["date"],
                                         "url": c["html_url"], "diff": "", "notes": ""})
    return list(items.values())


TITLE_RE = re.compile(
    r"update (?:dependency |helm release |module |github action )?(?P<dep>\S+?)"
    r"(?: docker tag| action| digest)? to (?P<ver>\S+)", re.I)


def group(items):
    """One entry per (repo, dependency), versions in the order they landed."""
    groups = {}
    for it in sorted(items, key=lambda i: i["when"]):
        m = TITLE_RE.search(it["title"])
        dep = m["dep"] if m else it["title"]
        g = groups.setdefault((it["repo"], dep), {
            "repo": it["repo"], "dependency": dep, "versions": [], "first_diff": it["diff"],
            "last_diff": it["diff"], "links": [], "notes": []})
        g["last_diff"] = it["diff"] or g["last_diff"]
        if m:
            g["versions"].append(m["ver"])
        g["links"].append(it["url"])
        if it["notes"]:
            g["notes"].append(it["notes"])
    for g in groups.values():
        g["from"] = diff_version(g["first_diff"], "-")
        g["to"] = diff_version(g["last_diff"], "+") or (g["versions"] or [None])[-1]
        g["bump"] = bump_type(g["from"], g["to"])
    return list(groups.values())


VERSION_TOKEN = re.compile(r"[\w.+-]*\d[\w.+-]*")


def diff_version(diff, sign):
    """The version on the first removed ("-") or added ("+") line of a diff."""
    for line in diff.splitlines():
        if line.startswith(sign):
            tokens = VERSION_TOKEN.findall(line)
            return tokens[-1] if tokens else None
    return None


def version_numbers(v):
    m = v and re.match(r"(?:v|build-)?(\d+(?:\.\d+)*)", v)
    return [int(n) for n in m[1].split(".")] if m else None


def bump_type(old, new):
    """major / minor / patch from the numeric parts; "other" if unparseable."""
    a, b = version_numbers(old), version_numbers(new)
    if not a or not b or len(a) == 1 or len(b) == 1:  # no scheme (build counters)
        return "other"
    a, b = a + [0, 0], b + [0, 0]
    if a[0] != b[0]:
        return "major"
    if a[1] != b[1]:
        return "minor"
    return "patch"


def github_repo_for(dep):
    """Best guess at the GitHub owner/repo behind an image or package name."""
    parts = dep.split("/")
    if len(parts) > 2 and "." in parts[0]:  # ghcr.io/owner/repo, lscr.io/...
        parts = parts[1:]
    if parts and "." in parts[0]:
        parts = parts[1:]
    return "/".join(parts) if len(parts) == 2 else None


def add_github_releases(g):
    repo = github_repo_for(g["dependency"])
    if not repo or g["notes"]:
        return
    total = 0
    for ver in g["versions"]:
        base = re.match(r"v?\d+(?:\.\d+)*", ver)
        candidates = dict.fromkeys(t for t in (ver, f"v{ver}", ver.lstrip("v"),
                                               base and base[0], base and f"v{base[0].lstrip('v')}") if t)
        for tag in candidates:
            try:
                rel = github(f"/repos/{repo}/releases/tags/{urllib.parse.quote(tag)}")
            except urllib.error.HTTPError:
                continue
            text = (rel.get("body") or "").strip()[:NOTES_PER_RELEASE]
            if text:
                g["notes"].append(f"Release {tag} ({rel['html_url']}):\n{text}")
                total += len(text)
            break
        if total >= NOTES_PER_GROUP:
            break


SYSTEM = """You write a morning digest of software updates for the person who runs a \
homelab Kubernetes cluster (k3s, Flux, self-hosted apps) and a few personal code \
repositories. Renovate updated these dependencies automatically in the last day; the \
reader wants to know what they got out of it without reading every changelog.

You get one entry per dependency: the repository, the versions it moved to (in order), \
the diff of the first bump (showing the version it came from), links, and release notes \
when they were found. For an entry with no notes whose update looks like more than a \
routine patch (a minor or major version, or an app the reader uses directly), use web \
search and web fetch to find its release notes. Skip the lookup for patch bumps, \
digest-only bumps and build tooling. Look up at most four dependencies, the ones the \
reader is most likely to care about, and fetch one page for each: the release page for \
that version, which a search result usually names.

Write for a reader skimming on a phone. Lead with what matters: new features they might \
want to use, breaking changes or required actions, deprecations, and security fixes. Be \
specific: name the feature, setting or behavior change in a few words. Don't pad: a \
routine bump gets no more than its name and versions.

Reply in exactly this format and nothing else:

HEADLINE: <one line under 120 characters: the update count and the one or two most \
notable changes>
---
## Notable
- **<name>** <from> → <to>: <what changed and why the reader might care> ([notes](<url>))
...
## Routine
<one comma-separated line: name to-version, for every remaining update>

Put "Nothing notable today." under Notable when nothing qualifies. Keep the markdown \
under 5000 characters."""


def summarize(groups):
    client = anthropic.Anthropic()
    messages = [{"role": "user", "content": json.dumps(groups, indent=1)}]
    # Fetched pages are most of the cost (an uncapped run read ~220k tokens of
    # them), so cap both the number of lookups and how much of a page is read.
    # Haiku takes the basic web tool versions; the others get dynamic filtering.
    search, fetch = (("web_search_20250305", "web_fetch_20250910") if IS_HAIKU
                     else ("web_search_20260209", "web_fetch_20260209"))
    tools = [{"type": search, "name": "web_search", "max_uses": 4},
             {"type": fetch, "name": "web_fetch", "max_uses": 4, "max_content_tokens": 5000}]
    # Server-side refusal fallback where the model has one (not Haiku).
    extra = {} if IS_HAIKU else {"betas": ["server-side-fallback-2026-07-01"],
                                 "fallbacks": "default"}
    for _ in range(5):
        response = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM,
            messages=messages,
            tools=tools,
            output_config={"effort": "medium"},
            **extra,
        )
        log(f"claude: stop={response.stop_reason} in={response.usage.input_tokens} "
            f"out={response.usage.output_tokens} model={response.model}")
        if response.stop_reason == "pause_turn":
            messages.append({"role": "assistant", "content": response.content})
            continue
        if response.stop_reason == "refusal":
            raise RuntimeError(f"Claude declined: {response.stop_details}")
        text = "".join(b.text for b in response.content if b.type == "text").strip()
        head, _, body = text.partition("\n---\n")
        headline = head.removeprefix("HEADLINE:").strip()
        if not body:  # format not followed; keep everything rather than lose it
            headline, body = f"{len(groups)} Renovate updates", text
        return headline, body.strip()
    raise RuntimeError("Claude kept pausing; gave up after 5 turns")


# Release-notes sections and lines worth surfacing without reading the rest.
KEY_HEADING = re.compile(r"break|feature|feat\b|new|highlight|security|deprecat|added|notable", re.I)
KEY_LINE = re.compile(r"break|deprecat|security|cve-|vulnerab|removed|migrat|⚠|\bfeat", re.I)
# The project's own dependency bumps, even under a "Features" heading.
SKIP_LINE = re.compile(r"\(deps?\)|\bdeps?:|\bbump|\bupdate (?:dependency|module|\S+ docker tag)|^chore", re.I)
RELEASE_URL = re.compile(r"https://(?:redirect\.)?github\.com/[^)\s\]]+/releases/tag/[^)\s\]]+")


def clean_line(line):
    line = re.sub(r"^\s*(?:[-*+]|\d+\.)\s+", "", line)           # bullet marker
    line = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", line)         # links -> text
    line = re.sub(r"<[^>]+>|`|\*\*|__", "", line)                  # html, code, bold
    line = re.sub(r"\s*\(?#\d+\)?|\s*\(?[0-9a-f]{7,40}\)?\b", "", line)  # PR refs, shas
    line = re.sub(r"\s+(?:by|in|thanks to)?\s*@\S+.*$", "", line)    # credits
    line = re.sub(r"\s+", " ", line).strip(" -:")
    return line if len(line) <= 140 else line[:137].rstrip() + "…"


def highlights(notes, limit=3):
    """A few lines from the notes: bullets under key headings, or key bullets anywhere."""
    found, heading = [], ""
    for raw in "\n".join(notes).splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#") or (line.startswith("**") and line.endswith("**")):
            heading = line
            continue
        if not re.match(r"(?:[-*+]|\d+\.)\s", line):
            continue
        if SKIP_LINE.search(clean_line(line)):
            continue
        if KEY_HEADING.search(heading) or KEY_LINE.search(line):
            text = clean_line(line)
            if len(text) > 8 and text.lower() not in (f.lower() for f in found):
                found.append(text)
        if len(found) >= limit:
            break
    return found


def notes_url(g):
    """The release page of the version it moved to, else any release, else the PR/commit."""
    urls = [u.replace("redirect.github.com", "github.com")
            for u in RELEASE_URL.findall("\n".join(g["notes"]))]
    target = version_numbers(g["to"])
    for u in urls:
        if target and version_numbers(re.sub(r"^\D*", "", u.rsplit("/", 1)[-1])) == target:
            return u
    if urls:
        return urls[0]
    return g["links"][-1] if g["links"] else None


def short_name(dep):
    return dep.rsplit("/", 1)[-1]


def plain_digest(groups):
    """Headline and markdown without AI: majors/minors are notable, the rest routine."""
    order = {"major": 0, "minor": 1}
    def is_notable(g):
        return g["bump"] in order and not any(d in g["dependency"] for d in ROUTINE_DEPS)
    notable = sorted(filter(is_notable, groups), key=lambda g: (order[g["bump"]], g["dependency"]))
    routine = [g for g in groups if not is_notable(g)]

    lines = ["## Notable"]
    for g in notable:
        line = f"- **{short_name(g['dependency'])}** {g['from'] or '?'} → {g['to']}"
        if g["bump"] == "major":
            line += " (major)"
        picked = highlights(g["notes"])
        if picked:
            line += ": " + "; ".join(picked)
        url = notes_url(g)
        if url:
            line += f" ([notes]({url}))"
        lines.append(line)
    if not notable:
        lines.append("Nothing notable today.")
    if routine:
        lines += ["## Routine", ", ".join(
            f"{short_name(g['dependency'])} {g['to']}" if g["to"]
            else g["dependency"] for g in routine)]

    counts = {b: sum(g["bump"] == b for g in notable) for b in ("major", "minor")}
    headline = f"{len(groups)} updates"
    parts = [f"{n} {b}" for b, n in counts.items() if n]
    if parts:
        headline += ": " + ", ".join(parts)
    names = ", ".join(f"{short_name(g['dependency'])} {g['to']}" for g in notable[:2])
    if names:
        headline += f" ({names}{', …' if len(notable) > 2 else ''})"
    return headline, "\n".join(lines)


def post(payload):
    if DRY_RUN or not HA_WEBHOOK_URL:
        print(json.dumps(payload, indent=2))
        return
    http(HA_WEBHOOK_URL, {"Content-Type": "application/json"},
         data=json.dumps(payload).encode(), accept="*/*")
    log("posted to Home Assistant")


def main():
    items = []
    for repo in GITEA_REPOS:
        items += collect_gitea(repo)
    items += collect_github()
    groups = group(items)
    for g in groups:
        add_github_releases(g)
    log(f"{len(items)} Renovate updates in {len(groups)} dependencies since {SINCE:%Y-%m-%d %H:%M}Z")

    payload = {"count": len(groups), "generated_at": dt.datetime.now(dt.timezone.utc).isoformat()}
    if not groups:
        post({**payload, "mode": "plain", "headline": "No Renovate updates yesterday",
              "markdown": ""})
        return 0
    if DRY_RUN or not os.getenv("ANTHROPIC_API_KEY"):
        headline, markdown = plain_digest(groups)
        post({**payload, "mode": "plain", "headline": headline, "markdown": markdown})
        return 0
    try:
        headline, markdown = summarize(groups)
    except (anthropic.APIError, RuntimeError) as e:
        log(f"Claude summary failed, sending the plain digest: {e!r}")
        headline, markdown = plain_digest(groups)
        post({**payload, "mode": "plain", "headline": f"{headline} (AI summary failed)",
              "markdown": markdown})
        return 1
    log(f"{headline}\n{markdown}")
    post({**payload, "mode": "claude", "headline": headline, "markdown": markdown})
    return 0


if __name__ == "__main__":
    sys.exit(main())
