import assert from "node:assert/strict";
import { dirname, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
import { getChatViewMeta } from "../src/platform-ui.ts";

const studioRoot = resolve(dirname(fileURLToPath(import.meta.url)), "..");

function createSsrServer() {
  return createServer({
    root: studioRoot,
    logLevel: "error",
    server: { middlewareMode: true, hmr: false, watch: null },
    appType: "custom",
    optimizeDeps: { noDiscovery: true },
    plugins: [
      {
        name: "stub-browser-only-terminal-pane-for-ssr",
        enforce: "pre",
        resolveId(id) {
          if (id === "./components/TerminalPane" || id.endsWith("/components/TerminalPane.tsx")) {
            return "\0ssr-stub:TerminalPane";
          }
          return null;
        },
        load(id) {
          if (id === "\0ssr-stub:TerminalPane") {
            return "export function TerminalPane() { return null; }";
          }
          return null;
        },
      },
    ],
  });
}

test("getChatViewMeta selects Desktop ESE Agent vs Android mobile Chat cleanly", () => {
  for (const platform of ["windows", "linux", "macos"]) {
    const meta = getChatViewMeta(platform);
    assert.equal(meta.navLabel, "ESE Agent");
    assert.equal(meta.title, "ESE Agent");
    assert.match(meta.subtitle, /Local-first coding & swarm agent/);
    assert.match(meta.subtitle, /remote LAN workstation/);
  }

  const androidMeta = getChatViewMeta("android");
  assert.equal(androidMeta.navLabel, "Chat");
  assert.equal(androidMeta.shortLabel, "Chat");
  assert.equal(androidMeta.title, "Chat");
  assert.equal(androidMeta.subtitle, "Talk directly to the active local model.");
});

test("AgentPane renders Desktop ESE Agent workspace cleanly on Windows and Linux", async () => {
  const vite = await createSsrServer();
  try {
    const { AgentPane } = await vite.ssrLoadModule("/src/components/AgentPane.tsx");

    for (const platform of ["windows", "linux"]) {
      const html = renderToStaticMarkup(
        React.createElement(AgentPane, {
          native: false,
          platform,
          chatStatus: {
            active: true,
            ready: true,
            modelId: "Qwen3-Coder-30B-A3B",
            baseUrl: "http://127.0.0.1:8080/v1",
          },
        }),
      );

      for (const required of [
        "Local Model",
        "Remote LAN",
        "Local Model Live",
        "Qwen3-Coder-30B-A3B",
        "Agent",
        "Swarm",
        "Chat",
        "Workspace directory",
        "Browse",
        "Ask on Writes",
        "Autonomous",
        "Ask All",
        "Memory",
        "New Session",
        "ESE Agent Workspace",
        "Inspect this repo &amp; summarize architecture",
        "Run tests &amp; fix failures",
        "Swarm: audit performance hotspots",
      ]) {
        assert.ok(
          html.includes(required),
          `Desktop (${platform}) AgentPane missing "${required}"`,
        );
      }

      if (platform === "windows") {
        assert.match(html, /C:\\Users\\you\\project/);
      } else {
        assert.match(html, /\/path\/to\/your\/workspace/);
      }
    }
  } finally {
    await vite.close();
  }
});

test("App renders ESE Agent on Desktop (windows, linux) and preserves lightweight Chat on Android", async () => {
  const vite = await createSsrServer();
  const origLocation = globalThis.location;
  Object.defineProperty(globalThis, "location", {
    value: { search: "?view=chat" },
    configurable: true,
  });
  try {
    const { default: App } = await vite.ssrLoadModule("/src/App.tsx");

    for (const desktopPlatform of ["windows", "linux"]) {
      const html = renderToStaticMarkup(
        React.createElement(App, { initialPlatform: desktopPlatform }),
      );
      assert.match(html, /<h1>ESE Agent<\/h1>/);
      assert.match(html, /Local-first coding &amp; swarm agent/);
      assert.match(html, /Remote LAN/);
      assert.match(html, /Workspace directory/);
      assert.match(html, /Swarm/);
      assert.ok(
        !html.includes("Chat with your local model"),
        `Desktop (${desktopPlatform}) should render AgentPane instead of mobile Chat`,
      );
    }

    const androidHtml = renderToStaticMarkup(
      React.createElement(App, { initialPlatform: "android" }),
    );
    assert.match(androidHtml, /<h1>Chat<\/h1>/);
    assert.match(androidHtml, /Talk directly to the active local model\./);
    assert.match(androidHtml, /Chat with your local model/);
    assert.ok(
      !androidHtml.includes("ESE Agent Workspace"),
      "Android must keep lightweight mobile Chat and not render Desktop AgentPane",
    );
    assert.ok(
      !androidHtml.includes("Remote LAN"),
      "Android mobile Chat must not leak Desktop AgentPane controls",
    );
  } finally {
    Object.defineProperty(globalThis, "location", {
      value: origLocation,
      configurable: true,
    });
    await vite.close();
  }
});
