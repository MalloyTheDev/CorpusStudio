# Workspace shell

Status: approved. Fixed regions were approved on 2026-12-22. This is the layout spec for the Tauri and React shell in `apps/web`. The grouped sidebar described in [`README.md`](README.md) stays as reference only.

Goal: make CorpusStudio feel modular, like Blender. Clickable workspace tabs across the top each open one area of the app, and each area is made of panels the user can show, hide and resize. The layout is remembered.

## Decision: fixed regions, not split-anywhere editors

Blender lets you split any editor in any direction and change what each one shows. This design does not do that. Every workspace has the same four fixed regions (below), and users can show, hide and resize them, but not split, move or re-dock them.

Why:

- It keeps the build small and needs no docking library.
- Every region has a known role, so keyboard and screen reader behavior stays predictable (WCAG 2.2 AA).
- Split-anywhere can be added later on top of the same tab registry if it turns out to be needed.

This is a real difference from "like Blender", and it was approved knowingly.

## Workspaces

Only areas that work end to end in the app today get a tab. No placeholder tabs.

| Tab | Status | Contents today | Source |
| --- | --- | --- | --- |
| Data | Real | Projects, Author, Import file | Data Studio view |
| Quality | Real | Dataset debt, gate run | Quality tab of Data Studio, moved to its own workspace |
| Runs | Real | Host probe, backend picker, plan, run, events | Platform view |
| Train | Later | Not in the app yet | Engine has train-check, train-run |
| Evaluation | Later | Not in the app yet | Engine has eval-run, suite-* |
| Arena | Later | Not in the app yet | Engine has arena-run |
| Versions | Later | Not in the app yet | Engine has dataset-version-* |
| Environments | Later | Not in the app yet | Engine has env-* |

A "Later" area gets a tab only when it has a working first screen and the Tauri commands behind it. Until then it does not appear anywhere in the app. The first build ships Data and Runs as tabs. Quality stays a Data sub-tab until a follow-up PR moves it into its own workspace, because it lives in `DataStudio.tsx`, which #911 and several #575 PRs also edit.

## Shell layout

```
+----------------------------------------------------------------------+
| CorpusStudio | Data  Quality  Runs*      Source v  Layout v  Theme   |
+------------+----------------------------------------+---------------+
| Sidebar    | Main area (workspace sub-tabs)         | Inspector     |
|            |                                        |               |
|            +----------------------------------------+               |
|            | Bottom panel (rejects, engine log)     |               |
+------------+----------------------------------------+---------------+
| Status bar: current workspace, item, runs in progress, layout saved  |
+----------------------------------------------------------------------+
```

`*` is the activity dot shown while a run is in progress.

| Region | Data | Quality | Runs |
| --- | --- | --- | --- |
| Sidebar | Projects, New project | Projects | Backend picker, lifecycle |
| Main | Author, Import file | Debt, gates | Run events |
| Bottom panel | Rejected rows (#911) | Gate output | Engine log (#910) |
| Inspector | Selected project details | Selected finding | Plan and fit details |

## Tab bar

- One `role="tablist"` with `aria-label="Workspaces"`. It reuses the tab keyboard handling and ARIA from the #575 tab-list PR, not a second copy.
- Arrow Left and Right move focus and switch tabs right away. Home and End go to the first and last tab. Only one Tab stop.
- Ctrl+1 to Ctrl+9 jump to a workspace from anywhere in the app.
- Each workspace is a `role="tabpanel"` labelled by its tab.
- Areas register into a tab registry (id, label, component, default layout), so each area is a self-contained module.

## Switching keeps state

- Every workspace stays mounted after its first visit. Hidden workspaces use the `hidden` attribute and are never unmounted.
- A run or import in progress keeps going when the user switches tabs.
- While a run is in progress, the Runs tab shows a dot and the tab's accessible name becomes "Runs, run in progress". The status bar says "Runs: 1 in progress".

## Panels and splitters

- The sidebar, bottom panel and inspector can each be shown, hidden or resized. The main area is always visible.
- Splitters are hand-written with React state and `style` props or CSS variables, following the WAI-ARIA window splitter pattern. Each one is a focusable `role="separator"` with `aria-orientation`, `aria-valuenow`, `aria-valuemin`, `aria-valuemax` and `aria-controls`.
- Arrow keys resize by 16px, Shift+Arrow by 64px, and Enter collapses or restores. Double-clicking resets the default size.
- Each panel has a minimum size, and a panel dragged below it collapses.
- Pointer targets are at least 24 by 24 CSS px (WCAG 2.5.8). Dragging always has a keyboard and menu alternative (WCAG 2.5.7).
- A panel's hide control is labelled "Hide sidebar", "Hide inspector" or "Hide bottom panel".
- Below about 900px window width, the sidebar and inspector collapse and open from toggle buttons.

## Panel behavior

- The inspector is read-only in v1 and follows the current selection.
- Rejections and parse errors are shown in place, with `role="alert"` when nothing was committed and `role="status"` otherwise. Rows are never dropped silently.
- Each panel shows a few fields up front and puts the rest behind an "Advanced" disclosure.
- Runs charts show the whole run, not a rolling window, and keep the "predicted, not measured" label on estimates.

## Layout menu

A "Layout" menu button in the top bar has:

- show or hide checkboxes for the sidebar, bottom panel and inspector in the current workspace
- "Reset layout", which restores the current workspace's defaults

## Saved layout

- Saved in `localStorage` under the key `cs.layout.v1`.
- It holds UI state only: the active workspace id, and for each workspace its panel sizes and which panels are hidden. It never holds paths, project ids, file names, dataset content or any other project data.
- On load it is validated and every size is clamped to the panel's limits. Invalid or unknown data is ignored and defaults are used. Reset layout is always available. A future format change uses a new key version.

## Browser without the desktop app

Data and Quality need the Tauri desktop app. In a plain browser their tabs still appear, and the panel says "This area needs the desktop app." They are never hidden or shown as broken.

## Security constraint (CSP)

Since #1014, the desktop app's content security policy only allows scripts and styles from the app's own files and network calls back to the app itself. So:

- No splitter, docking or layout library that injects `<style>` tags, runs inline scripts or calls outside hosts.
- React `style` props are fine.
- If anything ever needs the policy loosened, it goes to Security first and the policy is never relaxed in a feature PR.

- Fonts are bundled with the app, not loaded from outside hosts.
- Known problems: `cmdk` (its dialog injects a style element) and `react-resizable-panels` (uses adoptedStyleSheets, unverified) are not used.
- Any library is tested in the packaged Tauri build with devtools open, because `vite preview` does not apply the Tauri CSP.

The plan above needs no new dependency.

## Later work (not in the shell PRs)

- Data row browser: a paged table, with rejected rows and parse errors in the bottom panel. It is paged by hand at first. Virtualizing with `@tanstack/react-virtual` comes later in its own PR, after Security review and a check in the packaged Tauri build. Charts with `uplot` follow the same rule. The first shell PR adds no runtime library. It needs a new read-only Tauri command that wraps `examples-list`.
- Run history in Runs: needs a new read-only Tauri command that wraps `training-run-list`.
- A hand-built command palette.

## Build order

1. Land the #575 tab-list PR first, since the tab bar reuses its keyboard handling. Views move into the shell only after #909 to #913 land. Until #909, run events only arrive when a run ends, so a live run view would look frozen.
2. Shell PR: tab registry, tab bar and workspace panels, with no visual change. It doesn't touch `DataStudio.tsx` or `PlatformView.tsx`.
3. Land #911, #910 and #909 first, then one PR per view that moves it into the shell, right after its fixes are in.
4. Quality PR: move Quality out of `DataStudio.tsx` into its own workspace.
5. Panel layout PR: splitters, Layout menu, saved layout.
6. Tests for each step once the #1015 harness lands.

Branches are brought up to date by merging main, never by rebasing.
