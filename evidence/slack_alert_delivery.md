# Alertmanager → Slack delivery evidence (redacted)

* Workspace / channel: `Nu` / `#new-channel`, Slack app **nvda-alerts** (incoming webhook).
* Webhook URL: stored only in the git-ignored `.env` (`SLACK_WEBHOOK_URL`), written to
  `/tmp/slack_url` inside the Alertmanager container at start-up → **never committed**.
* Trigger: mock replay (`MOCK_SCENARIO=shift`, returns ×4 / volume ×3 from event 2, plus one
  injected HTTP 503 on the first prediction POST), session `mock-01`, 2026-12-05.

## Messages received in Slack (12:11 local, 07:11–07:14 UTC)
```
nvda-alerts APP
[FIRING] NvdaSubmissionFailures (roll 22I-1177)
Prediction submissions failing 1 failed POST /v1/predictions attempts in 10 minutes.
severity: warning | started: 2026-12-05 07:11:41.168 +0000 UTC

[FIRING] NvdaDriftDetected (roll 22I-1177)
NVDA data drift / prediction bias detected KS max statistic 0.416; automatic retraining was triggered.
severity: critical | started: 2026-12-05 07:14:28.403 +0000 UTC
```

## Alertmanager counters after delivery
```
alertmanager_notifications_total{integration="slack"} 2
alertmanager_notifications_failed_total{integration="slack",reason=*} 0
```
## Later notifications (screenshot `evidence/slack_alert.png`, 12:36–12:41 local)
The channel also shows the full alert lifecycle across the demo runs (`send_resolved: true`):
* `[FIRING] NvdaDriftDetected` — KS 0.416 (07:21:38 and 07:29:08 UTC runs)
* `[RESOLVED] NvdaDriftDetected` — KS 0.516 when the mock session finished
* `[RESOLVED] NvdaModelNotReady` — from the first demo run that had no model (wrong container
  paths, see DECISIONS §9 item 9), resolved after the fix
* `[RESOLVED] NvdaSubmissionFailures`

Screenshot: [`evidence/slack_alert.png`](slack_alert.png) — contains no webhook URL or token.
