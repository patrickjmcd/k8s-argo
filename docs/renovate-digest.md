# Renovate digest

Every morning at 07:00 (America/Chicago) the `renovate-digest` CronJob
(`cronjobs/renovate-digest.cronjob.yaml`, namespace `cron`) collects the last
24h of Renovate work and turns it into a short digest:

- **Gitea** (`GITEA_REPOS`, default `patrickjmcd/k8s-argo`): Renovate's commits on
  main (patch/minor updates are branch-automerged with no PR) and its merged PRs.
- **GitHub** (repos owned by `GITHUB_OWNER`): merged `renovate[bot]` PRs and
  branch-automerged commits. Repos also listed in `GITEA_REPOS` are skipped (the
  GitHub mirror would duplicate them).

Release notes come from Renovate's PR bodies, else from the GitHub release of
the image's `owner/repo`.

## Two modes

The 1Password item's `ANTHROPIC_API_KEY` field picks the mode: add or remove it,
no other change.

- **Plain (no key):** majors and minors go under *Notable*, each with up to
  three lines picked from its release notes (bullets under headings like
  Breaking / Features / Security, or lines mentioning breaking changes,
  deprecations, CVEs) and a link to the notes. Patches, digest bumps,
  build counters and `ROUTINE_DEPS` (default: Renovate itself) go on one
  *Routine* line. Free and predictable, but it can't judge what matters: a
  minor with nothing interesting still shows as notable, and a dependency with
  no notes found gets only a link.
- **Claude (key set):** Claude reads the notes and writes what changed and why
  you'd care, searching the web for notable updates with no notes. Model
  `claude-haiku-5-5` by default, a few cents a run; set `MODEL` on the CronJob
  to `claude-sonnet-5-5` or `claude-opus-5-5` for more judgment. Web lookups
  are capped (4 searches, 4 fetches of up to 5k tokens): an uncapped Opus run
  read ~220k tokens of fetched pages, about $0.95. If the call fails, the job
  sends the plain digest with "(AI summary failed)" in the headline and exits
  non-zero.

## Payload

```json
{"count": 17, "mode": "plain", "headline": "17 updates: 8 minor (legacy v26.15.0, aurral 3.3.0, …)", "markdown": "## Notable\n…", "generated_at": "2026-12-08T13:00:04+00:00"}
```

`count` is the number of dependencies (repeat bumps of one dependency count once).
A day with no updates posts `count: 0` and an empty `markdown`.

## Secrets

1Password item `vaults/Kubernetes/items/renovate-digest`:

| Field | Value |
|---|---|
| `ANTHROPIC_API_KEY` | Claude API key. Optional: leave it out for the plain digest |
| `GITHUB_TOKEN` | GitHub token; no scopes for public repos, repo read to include private ones |
| `HA_WEBHOOK_URL` | `http://192.168.1.21:8123/api/webhook/<id>` (LAN address: HA webhooks are local-only by default) |

Make a webhook id with `python3 -c 'import secrets; print(secrets.token_urlsafe(24))'`.

## Home Assistant

HA isn't in this repo (haos VM), so this is set up by hand.

1. `secrets.yaml`:

   ```yaml
   renovate_digest_webhook_id: <the same id as in HA_WEBHOOK_URL>
   ```

2. `configuration.yaml`: a trigger-based template sensor holds the latest digest
   (state = update count; it survives restarts). Attributes have no 255-character
   limit, unlike the state.

   ```yaml
   template:
     - triggers:
         - trigger: webhook
           webhook_id: !secret renovate_digest_webhook_id
           allowed_methods: [POST]
           local_only: true
       sensor:
         - name: Renovate digest
           unique_id: renovate_digest
           icon: mdi:package-up
           unit_of_measurement: updates
           state: "{{ trigger.json.count }}"
           attributes:
             headline: "{{ trigger.json.headline }}"
             markdown: "{{ trigger.json.markdown }}"
             generated_at: "{{ trigger.json.generated_at }}"
             mode: "{{ trigger.json.mode }}"
   ```

3. Automation: phone push with the headline. Tapping it opens the dashboard.
   Replace `mobile_app_CHANGE_ME` with your phone's notify service and
   `/lovelace/updates` with the dashboard path you use below.

   ```yaml
   alias: Renovate digest push
   triggers:
     - trigger: state
       entity_id: sensor.renovate_digest
       attribute: generated_at
   conditions:
     - condition: template
       value_template: "{{ trigger.from_state is not none }}"
     - condition: numeric_state
       entity_id: sensor.renovate_digest
       above: 0
   actions:
     - action: notify.mobile_app_CHANGE_ME
       data:
         title: Software updates
         message: "{{ state_attr('sensor.renovate_digest', 'headline') }}"
         data:
           url: /lovelace/updates          # iOS
           clickAction: /lovelace/updates  # Android
   mode: single
   ```

4. Dashboard: a Markdown card.

   ```yaml
   type: markdown
   title: Software updates
   content: |
     **{{ state_attr('sensor.renovate_digest', 'headline') }}**

     {{ state_attr('sensor.renovate_digest', 'markdown') }}

     <font color="grey">{{ as_timestamp(state_attr('sensor.renovate_digest', 'generated_at')) | timestamp_custom('%a %b %-d, %H:%M') }}</font>
   ```

## Running it

Run it now instead of waiting for 07:00:

```bash
kubectl -n cron create job renovate-digest-manual --from=cronjob/renovate-digest
kubectl -n cron logs -f job/renovate-digest-manual
```

Preview the plain digest without posting (from a machine that can reach Gitea):

```bash
GITEA_URL=https://git.x.pmcd.io GITHUB_TOKEN=$(gh auth token) \
  uv run --with anthropic python cronjobs/renovate-digest.py --dry-run
```
