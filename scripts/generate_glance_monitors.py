#!/usr/bin/env python3
"""Regenerates the glance 'Services' / 'Media Services' monitor widgets in
apps/glance/homelabapp.yaml (glance.yml) from HTTPRoutes across the repo.

An app opts in by setting, on its HTTPRoute (raw manifest):
  metadata:
    annotations:
      glance.pmcd.io/monitor: "true"
      glance.pmcd.io/monitor-title: "ArgoCD"      # optional, else derived from hostname
      glance.pmcd.io/monitor-group: "Services"    # optional, else apps/media/* -> "Media Services", else "Services"
      glance.pmcd.io/monitor-hostname: "a.b.c"    # optional, disambiguates multi-hostname routes
      glance.pmcd.io/monitor-path: "/admin/"      # optional, when / isn't a 2xx/3xx/401/403

or, for apps using the homelab-app Helm chart, in their values.yaml (a plain
key the chart itself ignores):
  glance:
    monitor: true
    title: "N8N"       # optional
    group: "Services"  # optional
    hostname: "a.b.c"  # optional

or, for HomelabApp (kro) instances, in spec.glance (declared in the RGD
schema, unused by kro itself); the hostname is spec.route.hostnames[0]:
  spec:
    glance:
      monitor: true
      title: "Navidrome"  # optional
      group: "Services"  # optional

Generated sites are spliced between marker comments in apps/glance/homelabapp.yaml:
  # BEGIN GLANCE-GENERATED:<group>
  ...
  # END GLANCE-GENERATED:<group>
Everything outside those markers (including static entries like Home
Assistant / PocketID, which have no in-repo HTTPRoute) is left untouched.

The same list is also written to core/blackbox-exporter/probes-generated.yaml
as one Prometheus Probe per group, so every monitored app gets an alerting
blackbox check. Targets without an in-repo flag go in probes-static.yaml.
"""
import pathlib
import re
import sys

import yaml

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
# glance runs as a HomelabApp; its config is spec.configMap.data["glance.yml"]
GLANCE_VALUES = REPO_ROOT / "apps/glance/homelabapp.yaml"
BLACKBOX_PROBES = REPO_ROOT / "core/blackbox-exporter/probes-generated.yaml"
ANNOTATION_PREFIX = "glance.pmcd.io/"


def title_from_hostname(hostname: str) -> str:
    label = hostname.split(".")[0]
    parts = re.split(r"[-_]", label)
    return " ".join(p.capitalize() for p in parts if p)


def default_group(path: pathlib.Path) -> str:
    return "Media Services" if "/media/" in path.relative_to(REPO_ROOT).as_posix() else "Services"


def pick_hostname(hostnames, override):
    if override:
        if override not in hostnames:
            raise ValueError(f"monitor-hostname override {override!r} not in hostnames {hostnames!r}")
        return override
    return hostnames[0]


def collect_from_httproutes():
    entries = []
    for path in REPO_ROOT.glob("**/*.yaml"):
        rel = path.relative_to(REPO_ROOT).as_posix()
        parts = rel.split("/")
        if "charts" in parts or "templates" in parts or parts[0] in (".claude", ".git"):
            continue  # Helm templates / Go-templated YAML, not rendered manifests
        try:
            text = path.read_text()
        except OSError:
            continue
        if "kind: HTTPRoute" not in text:
            continue
        try:
            docs = list(yaml.safe_load_all(text))
        except yaml.YAMLError as e:
            print(f"WARNING: skipping {rel}, not parseable YAML: {e}", file=sys.stderr)
            continue
        for doc in docs:
            if not doc or doc.get("kind") != "HTTPRoute":
                continue
            ann = (doc.get("metadata") or {}).get("annotations") or {}
            if ann.get(ANNOTATION_PREFIX + "monitor") != "true":
                continue
            hostnames = (doc.get("spec") or {}).get("hostnames") or []
            if not hostnames:
                print(f"ERROR: {rel} opts into glance monitoring but has no spec.hostnames", file=sys.stderr)
                sys.exit(1)
            hostname = pick_hostname(hostnames, ann.get(ANNOTATION_PREFIX + "monitor-hostname"))
            title = ann.get(ANNOTATION_PREFIX + "monitor-title") or title_from_hostname(hostname)
            group = ann.get(ANNOTATION_PREFIX + "monitor-group") or default_group(path)
            monitor_path = ann.get(ANNOTATION_PREFIX + "monitor-path", "")
            if monitor_path and not monitor_path.startswith("/"):
                print(f"ERROR: {rel} monitor-path {monitor_path!r} must start with /", file=sys.stderr)
                sys.exit(1)
            entries.append((group, title, f"https://{hostname}{monitor_path}", rel))
    return entries


def collect_from_helm_values():
    entries = []
    for path in REPO_ROOT.glob("apps/**/values.yaml"):
        rel = path.relative_to(REPO_ROOT).as_posix()
        try:
            doc = yaml.safe_load(path.read_text())
        except yaml.YAMLError as e:
            print(f"ERROR: failed to parse {rel}: {e}", file=sys.stderr)
            sys.exit(1)
        if not isinstance(doc, dict):
            continue
        glance_cfg = doc.get("glance") or {}
        if not glance_cfg.get("monitor"):
            continue
        httproute = doc.get("httproute") or {}
        if not httproute.get("enabled"):
            print(f"ERROR: {rel} sets glance.monitor but httproute.enabled is not true", file=sys.stderr)
            sys.exit(1)
        hostnames = httproute.get("hostnames") or []
        if not hostnames:
            print(f"ERROR: {rel} sets glance.monitor but has no httproute.hostnames", file=sys.stderr)
            sys.exit(1)
        hostname = pick_hostname(hostnames, glance_cfg.get("hostname"))
        title = glance_cfg.get("title") or title_from_hostname(hostname)
        group = glance_cfg.get("group") or default_group(path)
        entries.append((group, title, f"https://{hostname}", rel))
    return entries


def collect_from_homelabapps():
    entries = []
    for path in REPO_ROOT.glob("apps/**/*.yaml"):
        text = path.read_text()
        if "kind: HomelabApp" not in text:
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        try:
            docs = list(yaml.safe_load_all(text))
        except yaml.YAMLError as e:
            print(f"ERROR: failed to parse {rel}: {e}", file=sys.stderr)
            sys.exit(1)
        for doc in docs:
            if not isinstance(doc, dict) or doc.get("kind") != "HomelabApp":
                continue
            spec = doc.get("spec") or {}
            glance_cfg = spec.get("glance") or {}
            if not glance_cfg.get("monitor"):
                continue
            route = spec.get("route") or {}
            # Public-only apps (route.enabled: false) are monitored on their
            # first public hostname instead.
            if route.get("enabled") is False:
                hostnames = route.get("publicHostnames") or []
            else:
                hostnames = route.get("hostnames") or []
            if not hostnames:
                print(f"ERROR: {rel} sets spec.glance.monitor but has no route hostname to monitor", file=sys.stderr)
                sys.exit(1)
            hostname = hostnames[0]
            title = glance_cfg.get("title") or title_from_hostname(hostname)
            group = glance_cfg.get("group") or default_group(path)
            entries.append((group, title, f"https://{hostname}", rel))
    return entries


def render_sites(sites, indent):
    pad = " " * indent
    lines = []
    for title, url in sorted(sites):
        lines.append(f"{pad}- title: {title}")
        lines.append(f"{pad}  url: {url}")
        # A login wall (401) still means the app is up; matches the
        # blackbox http_up module's valid_status_codes.
        lines.append(f"{pad}  alt-status-codes: [401]")
    return lines


def render_probes(by_group):
    out = [
        "# GENERATED by scripts/generate_glance_monitors.py from the glance.monitor",
        "# flags -- don't edit; add hand-written targets to probes-static.yaml.",
    ]
    for group in sorted(by_group):
        slug = re.sub(r"[^a-z0-9]+", "-", group.lower()).strip("-")
        out += [
            "---",
            "apiVersion: monitoring.coreos.com/v1",
            "kind: Probe",
            "metadata:",
            f"  name: blackbox-https-{slug}",
            "  namespace: prometheus",
            "  labels:",
            "    release: kube-prometheus-stack",
            "spec:",
            "  jobName: blackbox-https",
            "  interval: 60s",
            "  module: http_up",
            "  prober:",
            "    url: prometheus-blackbox-exporter.prometheus.svc:9115",
            "  targets:",
            "    staticConfig:",
            "      labels:",
            f"        group: {slug}",
            "      static:",
        ]
        out += [f"        - {url}" for url in sorted(url for _, url in by_group[group])]
    return "\n".join(out) + "\n"


def write_if_changed(path, new_text, what):
    old_text = path.read_text() if path.exists() else None
    if new_text != old_text:
        path.write_text(new_text)
        print(f"{what} updated")
    else:
        print(f"{what} unchanged")


def main():
    all_entries = collect_from_httproutes() + collect_from_helm_values() + collect_from_homelabapps()

    seen_urls = {}
    by_group = {}
    for group, title, url, src in all_entries:
        if url in seen_urls:
            print(f"ERROR: {url} opted into glance monitoring from both {seen_urls[url]} and {src}", file=sys.stderr)
            sys.exit(1)
        seen_urls[url] = src
        by_group.setdefault(group, []).append((title, url))

    write_if_changed(BLACKBOX_PROBES, render_probes(by_group), "blackbox probes")

    text = GLANCE_VALUES.read_text()
    lines = text.split("\n")
    out = []
    skipping = False
    for line in lines:
        stripped = line.strip()
        if not skipping and stripped.startswith("# BEGIN GLANCE-GENERATED:"):
            group = stripped.split(":", 1)[1].strip()
            indent = len(line) - len(line.lstrip(" "))
            out.append(line)
            out.extend(render_sites(by_group.pop(group, []), indent))
            skipping = True
            continue
        if skipping and stripped.startswith("# END GLANCE-GENERATED:"):
            skipping = False
            out.append(line)
            continue
        if skipping:
            continue
        out.append(line)

    if by_group:
        print(
            f"ERROR: no '# BEGIN GLANCE-GENERATED:<group>' marker in {GLANCE_VALUES.relative_to(REPO_ROOT)} "
            f"for group(s): {', '.join(sorted(by_group))}",
            file=sys.stderr,
        )
        sys.exit(1)

    write_if_changed(GLANCE_VALUES, "\n".join(out), "glance monitor list")


if __name__ == "__main__":
    main()
