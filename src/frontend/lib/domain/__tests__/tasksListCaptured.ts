// Four real `tasks.list` tasks of this repo, captured on 2026-12-15 (long texts cut to 80 characters), otherwise unchanged:
//   factory tasks.list '{"repo":"/home/noob/git/gigachad-bot"}' --json
// A running and a done fast-lane task, a done task of a wave and a cancelled task of a wave.

export const CAPTURED_TASKS_LIST = {
  "tasks": [
    {
      "id": "7c1a6779-ca02-4731-9c88-2e1632a52978",
      "repo": "/home/noob/git/gigachad-bot",
      "branch": "feat-pi-the-tree-tab-is-removed-planning-7c1a6779",
      "title": "feat(pi): the Tree tab is removed; Planning/Building/Landed also show fast-lane tasks",
      "sessionId": "de38fe6d-16bb-4fc0-ac52-7607ab25ef60",
      "createdAt": "2026-12-15T23:33:33.683Z",
      "tag": "noob",
      "plan": null,
      "wave": null,
      "origin": "01a26a6d-5f96-70e5-85fb-fafba3f58d65",
      "role": "coder",
      "contextHandles": {
        "coder": "coder:7c1a6779-ca02-4731-9c88-2e1632a52978",
        "reviewer": null
      },
      "sessionPath": "/home/noob/.pi/agent/factory/sessions/--home-noob-git-gigachad-bot--/2026-12-15T",
      "state": "running",
      "round": 1,
      "reason": "start",
      "at": "2026-12-15T23:33:37.443Z",
      "question": null,
      "running": true,
      "interrupted": false,
      "settings": {
        "branch": "master",
        "maxRounds": 2,
        "outputReportTokens": 25000,
        "outputStopTokens": 100000,
        "lane": "fast"
      },
      "agents": {
        "coder": {
          "tier": "small",
          "model": "anthropic/claude-sonnet-5-5",
          "thinking": null
        }
      },
      "rounds": [
        {
          "round": 1,
          "trigger": "start",
          "coder": {
            "tier": "small",
            "model": "anthropic/claude-sonnet-5-5",
            "thinking": null
          }
        }
      ],
      "usage": {
        "input": 28,
        "output": 4100,
        "cacheRead": 655813,
        "cacheWrite": 52584,
        "cost": 0.2380973
      },
      "lastMessage": null,
      "context": 69288,
      "failure": null,
      "review": null,
      "minors": [],
      "notes": [],
      "merged": null,
      "flaky": [],
      "silentSince": "2026-12-15T23:34:27.437Z",
      "actions": [
        "tasks.cancel",
        "tasks.message"
      ]
    },
    {
      "id": "1b61542a-d53d-4020-a03f-cb21888ab77a",
      "repo": "/home/noob/git/gigachad-bot",
      "branch": "style-pi-the-brainstorm-sidebar-looks-li-1b61542a",
      "title": "style(pi): the brainstorm sidebar looks like the chat sidebar",
      "sessionId": "26e6ccd5-4233-4752-9d8b-db88588fe5b1",
      "createdAt": "2026-12-01T08:33:26.050Z",
      "tag": "noob",
      "plan": null,
      "wave": null,
      "origin": "01a216e4-cf38-7578-992b-da93acd3f09b",
      "role": "coder",
      "contextHandles": {
        "coder": "coder:1b61542a-d53d-4020-a03f-cb21888ab77a",
        "reviewer": null
      },
      "sessionPath": "/home/noob/.pi/agent/factory/sessions/--home-noob-git-gigachad-bot--/2026-12-01T",
      "state": "done",
      "round": 1,
      "reason": "merged",
      "at": "2026-12-01T08:36:35.979Z",
      "question": null,
      "running": false,
      "interrupted": false,
      "settings": {
        "branch": "master",
        "merge": "auto",
        "maxRounds": 2,
        "review": false,
        "lane": "fast"
      },
      "agents": {
        "coder": {
          "tier": "big",
          "model": "anthropic/claude-opus-5-5",
          "thinking": "medium"
        },
        "reviewer": {
          "tier": "big",
          "model": "anthropic/claude-opus-5-5",
          "thinking": null
        }
      },
      "rounds": [
        {
          "round": 1,
          "trigger": "start",
          "coder": {
            "tier": "big",
            "model": "anthropic/claude-opus-5-5",
            "thinking": "medium"
          }
        }
      ],
      "usage": {
        "input": 42,
        "output": 15102,
        "cacheRead": 1677422,
        "cacheWrite": 105537,
        "cost": 1.1653774000000001
      },
      "lastMessage": "The brainstorm sidebar now has the chat sidebar's look: same panel, header toggl",
      "context": 113443,
      "failure": null,
      "review": null,
      "minors": [],
      "notes": [],
      "merged": "3663c2224c527321b381533c4c3dbe49b374aff6",
      "mergedFiles": 3,
      "mergedConfig": false,
      "flaky": [],
      "silentSince": null,
      "actions": [
        "tasks.remove",
        "tasks.message"
      ]
    },
    {
      "id": "0c95f3dd-882b-4c94-b87a-63136d2ca4ed",
      "repo": "/home/noob/git/gigachad-bot",
      "branch": "feat-a-redeploy-updates-the-production-c-0c95f3dd",
      "title": "feat: a redeploy updates the production clone of the agent factory",
      "sessionId": "2acd764a-c901-4960-9e62-93eac3e94ed2",
      "createdAt": "2026-11-29T13:42:02.804Z",
      "tag": "dev/1",
      "plan": "gigachad-bot/factory-ui",
      "wave": "484f4011-cd20-4a7e-8a95-723a8537e59f",
      "origin": "01a216e4-cf38-7578-992b-da93acd3f09b",
      "role": "coder",
      "contextHandles": {
        "coder": "coder:0c95f3dd-882b-4c94-b87a-63136d2ca4ed",
        "reviewer": "reviewer:484f4011-cd20-4a7e-8a95-723a8537e59f"
      },
      "sessionPath": "/home/noob/.pi/agent/factory/waves/484f4011-cd20-4a7e-8a95-723a8537e59f/sessions",
      "state": "done",
      "round": 1,
      "reason": "merged",
      "at": "2026-11-29T13:43:34.241Z",
      "question": null,
      "running": false,
      "interrupted": false,
      "settings": {
        "branch": "factory-ui-dev-1",
        "merge": "auto",
        "maxRounds": 2,
        "review": false
      },
      "agents": {
        "coder": {
          "tier": "small",
          "model": "anthropic/claude-sonnet-5-5",
          "thinking": null
        },
        "reviewer": {
          "tier": "big",
          "model": "anthropic/claude-opus-5-5",
          "thinking": null
        }
      },
      "rounds": [
        {
          "round": 1,
          "trigger": "start",
          "coder": {
            "tier": "small",
            "model": "anthropic/claude-sonnet-5-5",
            "thinking": null
          }
        }
      ],
      "usage": {
        "input": 18,
        "output": 3523,
        "cacheRead": 112095,
        "cacheWrite": 51707,
        "cost": 0.2974378
      },
      "lastMessage": "`redeploy.sh` now updates the production factory clone as one step. `bash -n red",
      "context": 31056,
      "failure": null,
      "review": {
        "round": 1,
        "status": "ok",
        "approved": true,
        "findings": []
      },
      "minors": [],
      "notes": [],
      "merged": "696b33d9c9398e2d19c4bfe6524d31944b5f9da5",
      "mergedFiles": 2,
      "mergedConfig": false,
      "flaky": [],
      "silentSince": null,
      "actions": [
        "tasks.remove"
      ]
    },
    {
      "id": "1a4deeb1-04c6-481e-8aa0-acb9fb4edee1",
      "repo": "/home/noob/git/gigachad-bot",
      "branch": "build-frontend-drop-the-agent-factory-pa-1a4deeb1",
      "title": "build(frontend): drop the agent-factory package, the types come from the factory release",
      "sessionId": "25fc78eb-c5da-4532-a84a-9f40e0e6949c",
      "createdAt": "2026-12-10T11:39:02.135Z",
      "tag": "lean-4/specification-48",
      "plan": "gigachad-bot/lean-4",
      "wave": "5fd3c19e-ddf2-4c96-8291-c4c10dd7ea24",
      "origin": null,
      "role": "coder",
      "contextHandles": {
        "coder": "coder:1a4deeb1-04c6-481e-8aa0-acb9fb4edee1",
        "reviewer": "reviewer:5fd3c19e-ddf2-4c96-8291-c4c10dd7ea24"
      },
      "sessionPath": "/home/noob/.pi/agent/factory/waves/5fd3c19e-ddf2-4c96-8291-c4c10dd7ea24/sessions",
      "state": "cancelled",
      "round": 2,
      "reason": "cancelled",
      "at": "2026-12-10T11:41:28.863Z",
      "question": null,
      "running": false,
      "interrupted": false,
      "settings": {
        "branch": "lean-4-lean-4-specification-48",
        "merge": "auto",
        "maxRounds": 2,
        "review": false
      },
      "agents": {
        "coder": {
          "tier": "small",
          "model": "anthropic/claude-sonnet-5-5",
          "thinking": null
        },
        "reviewer": {
          "tier": "big",
          "model": "anthropic/claude-opus-5-5",
          "thinking": null
        }
      },
      "rounds": [
        {
          "round": 1,
          "trigger": "start",
          "coder": {
            "tier": "small",
            "model": "anthropic/claude-sonnet-5-5",
            "thinking": null
          }
        },
        {
          "round": 2,
          "trigger": "gates",
          "coder": {
            "tier": "small",
            "model": "anthropic/claude-sonnet-5-5",
            "thinking": null
          }
        }
      ],
      "usage": {
        "input": 30,
        "output": 2624,
        "cacheRead": 361948,
        "cacheWrite": 67567,
        "cost": 0.23141230000000002
      },
      "lastMessage": "Blocked, with no further change from me. The types gate's remaining failures are",
      "context": 40922,
      "failure": null,
      "review": null,
      "minors": [],
      "notes": [],
      "merged": null,
      "flaky": [],
      "silentSince": null,
      "actions": [
        "tasks.remove"
      ]
    }
  ]
}
