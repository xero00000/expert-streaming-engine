import assert from "node:assert/strict";
import { dirname, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { createServer } from "vite";
import {
  buildLanPairingCode,
  DEFAULT_LAN_REMOTE_PORT,
  normalizeLanControlUrl,
  parseLanPairingInput,
} from "../src/lan-remote-client.ts";
import { getRemoteAgentViewMeta } from "../src/platform-ui.ts";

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

test("normalizeLanControlUrl and parseLanPairingInput handle LAN hosts, URIs, JSON, and shorthand cleanly", () => {
  assert.equal(normalizeLanControlUrl("198.51.100.10"), `http://198.51.100.10:${DEFAULT_LAN_REMOTE_PORT}`);
  assert.equal(normalizeLanControlUrl("workstation.local:9000/api/lan/ping"), "http://workstation.local:9000");
  assert.equal(normalizeLanControlUrl("https://pc.example.com/api/lan/agent/status"), "https://pc.example.com");
  assert.throws(() => normalizeLanControlUrl(""));
  assert.throws(() => normalizeLanControlUrl("ftp://198.51.100.10"));

  const code = buildLanPairingCode("198.51.100.10", 8765, "482 915");
  assert.equal(code, "ese-lan://pair?host=198.51.100.10&port=8765&pin=482915");

  const fromUri = parseLanPairingInput(code);
  assert.deepEqual(fromUri, {
    host: "198.51.100.10",
    port: 8765,
    baseUrl: "http://198.51.100.10:8765",
    pin: "482915",
    token: undefined,
  });

  const fromJson = parseLanPairingInput('{"host":"workstation.local","port":8766,"pin":"112233"}');
  assert.deepEqual(fromJson, {
    host: "workstation.local",
    port: 8766,
    baseUrl: "http://workstation.local:8766",
    pin: "112233",
    token: undefined,
  });

  const fromHash = parseLanPairingInput("198.51.100.20:8765#654321");
  assert.deepEqual(fromHash, {
    host: "198.51.100.20",
    port: 8765,
    baseUrl: "http://198.51.100.20:8765",
    pin: "654321",
  });

  assert.equal(parseLanPairingInput("not-a-pairing-code"), null);
});

test("getRemoteAgentViewMeta returns mobile PC Agent metadata on Android", () => {
  const androidMeta = getRemoteAgentViewMeta("android");
  assert.equal(androidMeta.navLabel, "PC Agent");
  assert.equal(androidMeta.shortLabel, "PC Agent");
  assert.equal(androidMeta.title, "Remote PC Agent");
  assert.match(androidMeta.subtitle, /Desktop PC over LAN/);
});

test("Desktop HotspotPane exposes Remote Agent Control panel and Android renders Remote PC Agent view", async () => {
  const vite = await createSsrServer();
  const origLocation = globalThis.location;
  Object.defineProperty(globalThis, "location", {
    value: { search: "?view=remote" },
    configurable: true,
  });
  try {
    const [{ HotspotPane }, { default: App }] = await Promise.all([
      vite.ssrLoadModule("/src/components/HotspotPane.tsx"),
      vite.ssrLoadModule("/src/App.tsx"),
    ]);

    const desktopLanHtml = renderToStaticMarkup(
      React.createElement(HotspotPane, {
        native: false,
        platform: "linux",
        models: [],
      }),
    );
    for (const required of [
      "Remote Agent Control over LAN",
      "Remote Agent Control",
      "6-Digit Pairing PIN",
      "Rotate PIN",
      "Copy Pairing Code",
      "Enable Remote Control",
      "LAN Security Notice:",
    ]) {
      assert.ok(
        desktopLanHtml.includes(required),
        `Desktop LAN Server panel missing "${required}"`,
      );
    }

    const androidRemoteHtml = renderToStaticMarkup(
      React.createElement(App, { initialPlatform: "android" }),
    );
    for (const required of [
      "<h1>Remote PC Agent</h1>",
      "Connect to Desktop ESE Agent",
      "Quick Paste Pairing Code",
      "PC LAN IP or Hostname",
      "6-Digit Pairing PIN",
      "Test PC",
      "Pair &amp; Connect",
      "PC Agent",
      "Chat",
      "Hotspot",
    ]) {
      assert.ok(
        androidRemoteHtml.includes(required),
        `Android Remote PC Agent view missing "${required}"`,
      );
    }
  } finally {
    Object.defineProperty(globalThis, "location", {
      value: origLocation,
      configurable: true,
    });
    await vite.close();
  }
});
