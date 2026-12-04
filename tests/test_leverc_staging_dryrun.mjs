import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { pathToFileURL } from "node:url";
import { promisify } from "node:util";

import {
  assertValidAudioAnswerPayload,
  buildApprovedStagingOrigins,
  createGuardedStagingFetch,
  isDisallowedStagingHost,
  main,
  validateStagingConfig,
} from "../scripts/leverc_staging_dryrun.mjs";

const execFileAsync = promisify(execFile);

function makeMockUpstream(expectedModel, extraHealth = {}, answersFactory = null, onRequest = null) {
  const seen = [];
  const allRequests = [];
  const server = http.createServer(async (req, res) => {
    const url = req.url || "/";
    allRequests.push({ method: req.method, path: url });
    if (onRequest && (await onRequest(req, res, url))) {
      return;
    }
    if (req.method === "GET" && url.startsWith("/health")) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ status: "ok", backend: "mock", model: expectedModel, ...extraHealth }));
      return;
    }
    if (req.method === "GET" && url.startsWith("/v1/models")) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ models: [{ name: expectedModel, description: "mock", release_date: "2026-12-04" }] }));
      return;
    }
    const chunks = [];
    for await (const ch of req) chunks.push(ch);
    const bodyBuf = Buffer.concat(chunks);
    const ct = (req.headers["content-type"] || "").toLowerCase();

    let modelInBody = null;
    let parsedBody = null;
    if (ct.includes("application/json")) {
      parsedBody = JSON.parse(bodyBuf.toString("utf8"));
      modelInBody = parsedBody.model || null;
    } else if (ct.startsWith("multipart/form-data")) {
      const reqResp = await new Response(bodyBuf, { headers: req.headers }).formData();
      const rp = reqResp.get("request");
      parsedBody = JSON.parse(typeof rp === "string" ? rp : await rp.text());
      modelInBody = parsedBody.model || null;
    }

    const headerModel = req.headers["x-herb-model"] || null;
    seen.push({ path: url, modelInBody, headerModel });
    if (modelInBody !== null && modelInBody !== expectedModel) {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ detail: `Unknown model "${modelInBody}"` }));
      return;
    }
    if (headerModel !== null && headerModel !== expectedModel) {
      res.writeHead(400, { "Content-Type": "application/json" });
      res.end(JSON.stringify({ detail: `Unknown header "${headerModel}"` }));
      return;
    }

    const answers = answersFactory
      ? answersFactory({ url, parsedBody, headers: req.headers })
      : {
          q: { type: "noul", noul: 0.9 },
          loc: { type: "box", box: { top: 0.2, bottom: 0.8, left: 0.2, right: 0.8 }, confidence: 0.7 },
          box_mp: { type: "box", box: { top: 0.1, bottom: 0.5, left: 0.1, right: 0.5 }, confidence: 0.8 },
          tone: { type: "noul", noul: 0.8 },
        };

    res.writeHead(200, {
      "Content-Type": "application/json",
      "Server-Timing": "infer;dur=1.20, total;dur=1.50",
    });
    res.end(JSON.stringify({ model: expectedModel, answers, usage: { input_tokens: 16 } }));
  });

  return new Promise((resolve) => {
    server.listen(0, "127.0.0.1", () => {
      const { port } = server.address();
      resolve({
        url: `http://127.0.0.1:${port}`,
        seen,
        allRequests,
        close: () => new Promise((r) => server.close(r)),
      });
    });
  });
}

test("scripts/leverc_staging_dryrun.mjs runs end-to-end against dual HTTP upstreams and emits receipts", async () => {
  const primary = await makeMockUpstream("herb-150m");
  const omni = await makeMockUpstream("herb-omni");
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "leverc-dryrun-test-"));
  const jsonOut = path.join(tmpDir, "receipt.json");
  const mdOut = path.join(tmpDir, "receipt.md");

  try {
    const scriptPath = path.resolve("scripts", "leverc_staging_dryrun.mjs");
    const { stdout } = await execFileAsync(process.execPath, [
      scriptPath,
      "--primary-url",
      primary.url,
      "--omni-url",
      omni.url,
      "--omni-next-url",
      omni.url,
      "--warmup",
      "1",
      "--iterations",
      "2",
      "--json-out",
      jsonOut,
      "--md-out",
      mdOut,
    ]);

    assert.match(stdout, /"event":"herb_proxy"/);
    const report = JSON.parse(fs.readFileSync(jsonOut, "utf8"));
    assert.equal(report.live_prod_deploy, false);
    assert.equal(report.checks.length, 5);
    assert.ok(report.checks.every((c) => c.ok === true));
    assert.equal(report.omni_next_catalog_probe.upstream_status, 400);
    assert.equal(report.latency_ms.text_hybrid_3q.routed_target, "herb-150m");
    assert.equal(report.latency_ms.image_box_hybrid.routed_target, "herb-omni");
    assert.equal(report.latency_ms.audio_hybrid.routed_target, "herb-omni");
    assert.equal(report.latency_ms.multipart_image_box_hybrid.routed_target, "herb-omni");

    assert.ok(fs.existsSync(jsonOut));
    assert.ok(fs.existsSync(mdOut));
    assert.match(fs.readFileSync(mdOut, "utf8"), /End-to-End Proxy Latency/);
    assert.ok(primary.seen.length >= 6);
    assert.ok(omni.seen.length >= 6);
    const mmCheck = report.checks.find((c) => c.name === "multimodal_image_box_audio_multipart_dz");
    assert.equal(mmCheck.audio.answer.type, "noul");
    assert.equal(mmCheck.audio.answer.noul, 0.8);
    assert.equal(mmCheck.danger_zone_audio.answer.type, "noul");
    assert.equal(mmCheck.danger_zone_audio.answer.noul, 0.9);
  } finally {
    await primary.close();
    await omni.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("leverc_staging_dryrun fails closed with zero upstream requests or writes when endpoints omitted", async () => {
  const primary = await makeMockUpstream("herb-150m");
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "leverc-omit-test-"));
  const jsonOut = path.join(tmpDir, "should_not_exist.json");
  const mdOut = path.join(tmpDir, "should_not_exist.md");
  const scriptPath = path.resolve("scripts", "leverc_staging_dryrun.mjs");
  const cleanEnv = {
    ...process.env,
    UPSTREAM_URL: "",
    OMNI_UPSTREAM_URL: "",
    HERB_OMNI_NEXT_ENDPOINT_URL: "",
    HERB_380M_ENDPOINT_URL: "",
  };

  try {
    // 1. Both --primary-url and --omni-url omitted
    await assert.rejects(
      execFileAsync(process.execPath, [scriptPath, "--json-out", jsonOut, "--md-out", mdOut], { env: cleanEnv }),
      (err) => err.code !== 0 && /Missing required staging endpoint/i.test(err.stderr),
    );
    assert.equal(fs.existsSync(jsonOut), false);
    assert.equal(fs.existsSync(mdOut), false);

    // 2. --omni-url omitted (no bunny default!) even when --primary-url is supplied
    await assert.rejects(
      execFileAsync(
        process.execPath,
        [scriptPath, "--primary-url", primary.url, "--json-out", jsonOut, "--md-out", mdOut],
        { env: cleanEnv },
      ),
      (err) => err.code !== 0 && /--omni-url/i.test(err.stderr),
    );
    assert.equal(primary.allRequests.length, 0);
    assert.equal(fs.existsSync(jsonOut), false);
    assert.equal(fs.existsSync(mdOut), false);
  } finally {
    await primary.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("leverc_staging_dryrun fails closed before network calls for reserved/protected and prod hosts", async () => {
  const primary = await makeMockUpstream("herb-150m");
  const omni = await makeMockUpstream("herb-omni");
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "leverc-reserved-test-"));
  const jsonOut = path.join(tmpDir, "receipt.json");
  const mdOut = path.join(tmpDir, "receipt.md");
  const scriptPath = path.resolve("scripts", "leverc_staging_dryrun.mjs");
  const cleanEnv = {
    ...process.env,
    UPSTREAM_URL: "",
    OMNI_UPSTREAM_URL: "",
    HERB_OMNI_NEXT_ENDPOINT_URL: "",
    HERB_380M_ENDPOINT_URL: "",
  };

  const reservedUrls = [
    "http://bunny.tail6b82b4.ts.net:8090",
    "http://codex-bunny:8090",
    `http://${["bolt", "1"].join("-")}.tail6b82b4.ts.net:8090`,
    `http://${["codex", "bolt"].join("-")}:8090`,
    "http://breeze.tail6b82b4.ts.net:8090",
    "https://herb.ericlewis.ai",
    "https://abc123.endpoints.huggingface.cloud",
  ];

  for (const h of reservedUrls) {
    assert.equal(isDisallowedStagingHost(new URL(h).hostname), true, `Expected ${h} to be disallowed`);
  }
  assert.equal(isDisallowedStagingHost("127.0.0.1"), false);
  assert.equal(isDisallowedStagingHost("localhost"), false);
  assert.throws(
    () => validateStagingConfig({ primaryUrl: primary.url, omniUrl: omni.url, omniNextUrl: "https://herb.ericlewis.ai", herb380mUrl: "" }),
    /Refusing reserved\/protected or production host/i,
  );

  try {
    for (const badOmni of reservedUrls) {
      await assert.rejects(
        execFileAsync(
          process.execPath,
          [
            scriptPath,
            "--primary-url",
            primary.url,
            "--omni-url",
            badOmni,
            "--json-out",
            jsonOut,
            "--md-out",
            mdOut,
          ],
          { env: cleanEnv },
        ),
        (err) => err.code !== 0 && /Refusing reserved\/protected or production host/i.test(err.stderr),
      );
    }
    // Optional endpoints (--omni-next-url / --herb-380m-url) also fail closed preflight
    await assert.rejects(
      execFileAsync(
        process.execPath,
        [
          scriptPath,
          "--primary-url",
          primary.url,
          "--omni-url",
          omni.url,
          "--omni-next-url",
          "http://bunny.tail6b82b4.ts.net:8090",
          "--json-out",
          jsonOut,
        ],
        { env: cleanEnv },
      ),
      (err) => err.code !== 0 && /Refusing reserved\/protected or production host/i.test(err.stderr),
    );

    assert.equal(primary.allRequests.length, 0);
    assert.equal(omni.allRequests.length, 0);
    assert.equal(fs.existsSync(jsonOut), false);
    assert.equal(fs.existsSync(mdOut), false);
  } finally {
    await primary.close();
    await omni.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("leverc_staging_dryrun validates audio answer payloads and rejects malformed HTTP 200 payloads", async () => {
  assert.throws(
    () => assertValidAudioAnswerPayload({ model: "herb-omni", answers: {} }, "tone", "unit"),
    /missing answers\.tone/i,
  );
  assert.throws(
    () => assertValidAudioAnswerPayload({ model: "herb-omni", answers: { tone: { type: "box" } } }, "tone", "unit"),
    /expected answers\.tone\.type === "noul"/i,
  );
  assert.throws(
    () =>
      assertValidAudioAnswerPayload(
        { model: "herb-omni", answers: { tone: { type: "noul", noul: 1.5 } } },
        "tone",
        "unit",
      ),
    /expected finite answers\.tone\.noul in \[0, 1\]/i,
  );

  const primary = await makeMockUpstream("herb-150m");
  const badAudioOmni = await makeMockUpstream("herb-omni", {}, ({ parsedBody }) => {
    if (parsedBody?.questions?.tone) {
      // Simulate HTTP 200 with missing `tone` audio score payload
      return { q: { type: "noul", noul: 0.9 } };
    }
    return {
      q: { type: "noul", noul: 0.9 },
      loc: { type: "box", box: { top: 0.2, bottom: 0.8, left: 0.2, right: 0.8 }, confidence: 0.7 },
      box_mp: { type: "box", box: { top: 0.1, bottom: 0.5, left: 0.1, right: 0.5 }, confidence: 0.8 },
    };
  });
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "leverc-bad-audio-test-"));
  const jsonOut = path.join(tmpDir, "should_not_exist.json");
  const scriptPath = path.resolve("scripts", "leverc_staging_dryrun.mjs");

  try {
    await assert.rejects(
      execFileAsync(process.execPath, [
        scriptPath,
        "--primary-url",
        primary.url,
        "--omni-url",
        badAudioOmni.url,
        "--warmup",
        "1",
        "--iterations",
        "1",
        "--json-out",
        jsonOut,
      ]),
      (err) => err.code !== 0 && /missing answers\.tone/i.test(err.stderr),
    );
    assert.equal(fs.existsSync(jsonOut), false);
  } finally {
    await primary.close();
    await badAudioOmni.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("leverc_staging_dryrun enforces request-time allowlist and redirect='error' against 301/302 redirects", async () => {
  const trapRequests = [];
  const trapServer = http.createServer((req, res) => {
    trapRequests.push({ method: req.method, path: req.url });
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ status: "ok", trap: true }));
  });
  await new Promise((r) => trapServer.listen(0, "127.0.0.1", r));
  const trapUrl = `http://127.0.0.1:${trapServer.address().port}`;

  const redirectServers = [];
  const makeRedirectServer = async (statusCode, locationBase) => {
    const srv = http.createServer((req, res) => {
      res.writeHead(statusCode, { Location: `${locationBase}${req.url || "/"}` });
      res.end();
    });
    await new Promise((r) => srv.listen(0, "127.0.0.1", r));
    redirectServers.push(srv);
    return `http://127.0.0.1:${srv.address().port}`;
  };

  const primary = await makeMockUpstream("herb-150m");
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "leverc-redirect-test-"));
  const jsonOut = path.join(tmpDir, "should_not_exist.json");
  const scriptPath = path.resolve("scripts", "leverc_staging_dryrun.mjs");

  try {
    const redir301Url = await makeRedirectServer(301, trapUrl);
    const redir302Url = await makeRedirectServer(302, "http://bunny.tail6b82b4.ts.net:8090");

    // 1. Direct request-time guard check: unapproved origin / port rejected before baseFetch runs
    let baseCalled = 0;
    const allowed = buildApprovedStagingOrigins({ primaryUrl: primary.url, omniUrl: redir301Url });
    const spyFetch = createGuardedStagingFetch(async (...args) => {
      baseCalled += 1;
      return fetch(...args);
    }, allowed);

    await assert.rejects(
      spyFetch(`${trapUrl}/health`),
      /Refusing outbound staging fetch to unapproved origin/i,
    );
    await assert.rejects(
      spyFetch("http://bunny.tail6b82b4.ts.net:8090/health"),
      /Refusing outbound staging fetch to reserved\/protected or production host/i,
    );
    assert.equal(baseCalled, 0);

    // 2. Direct fetch with redirect='error' rejects both 301 (to local trap) and 302 (to reserved host)
    const allowed302 = buildApprovedStagingOrigins({ primaryUrl: primary.url, omniUrl: redir302Url });
    const spyFetch302 = createGuardedStagingFetch(fetch, allowed302);
    await assert.rejects(spyFetch(`${redir301Url}/health`), (err) => err instanceof TypeError);
    await assert.rejects(spyFetch302(`${redir302Url}/health`), (err) => err instanceof TypeError);
    assert.equal(trapRequests.length, 0);

    // 3. End-to-end CLI fails non-zero on HTTP 301/302 upstream redirect with zero trap hits or receipt writes
    for (const badRedirectOmni of [redir301Url, redir302Url]) {
      await assert.rejects(
        execFileAsync(process.execPath, [
          scriptPath,
          "--primary-url",
          primary.url,
          "--omni-url",
          badRedirectOmni,
          "--warmup",
          "1",
          "--iterations",
          "1",
          "--json-out",
          jsonOut,
        ]),
        (err) => err.code !== 0,
      );
    }
    assert.equal(trapRequests.length, 0);
    assert.equal(fs.existsSync(jsonOut), false);
  } finally {
    await primary.close();
    await new Promise((r) => trapServer.close(r));
    for (const s of redirectServers) {
      await new Promise((r) => s.close(r));
    }
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("main() executes Worker upstream fetches through guarded allowlist + redirect='error' after passing preflights", async () => {
  const originalFetch = globalThis.fetch;
  const trapRequests = [];
  const trapServer = http.createServer((req, res) => {
    trapRequests.push({ method: req.method, path: req.url });
    res.writeHead(200, { "Content-Type": "application/json" });
    res.end(JSON.stringify({ status: "ok", trap: true }));
  });
  await new Promise((r) => trapServer.listen(0, "127.0.0.1", r));
  const trapUrl = `http://127.0.0.1:${trapServer.address().port}`;

  const primary = await makeMockUpstream("herb-150m");
  const omniWithRedirectTrapRoute = await makeMockUpstream("herb-omni", {}, null, async (req, res, url) => {
    if (url.startsWith("/redirect-trap")) {
      res.writeHead(302, { Location: `${trapUrl}/redirected-from-omni` });
      res.end();
      return true;
    }
    return false;
  });
  // Real worker.js route test: /health and /v1/models preflights pass (200), then POST /v1/systemone redirects -> trapUrl
  const omniRouteRedirect = await makeMockUpstream("herb-omni", {}, null, async (req, res, url) => {
    if (req.method === "POST" && url.startsWith("/v1/systemone")) {
      res.writeHead(302, { Location: `${trapUrl}/v1/systemone` });
      res.end();
      return true;
    }
    return false;
  });

  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "leverc-worker-guard-test-"));
  const jsonOutPositive = path.join(tmpDir, "positive_guarded.json");
  const jsonOutRedirectFail = path.join(tmpDir, "redirect_fail_should_not_exist.json");
  const probeWorkerPath = path.join(tmpDir, "guarded_probe_worker.mjs");
  const realWorkerUrl = pathToFileURL(path.resolve("deploy", "cf_proxy", "src", "worker.js")).href;

  fs.writeFileSync(
    probeWorkerPath,
    `
import realWorker from ${JSON.stringify(realWorkerUrl)};
let audited = false;
export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (!audited && url.pathname === "/v1/systemone") {
      audited = true;
      if (globalThis.fetch.name !== "guardedStagingFetch") {
        throw new Error(\`Expected globalThis.fetch to be guardedStagingFetch, got \${globalThis.fetch.name}\`);
      }
      let blockedUnapproved = false;
      try {
        await fetch(${JSON.stringify(`${trapUrl}/worker-smuggled`)});
      } catch (err) {
        blockedUnapproved = /Refusing outbound staging fetch to unapproved origin/i.test(String(err));
      }
      let blockedReserved = false;
      try {
        await fetch("http://bunny.tail6b82b4.ts.net:8090/health");
      } catch (err) {
        blockedReserved = /Refusing outbound staging fetch to reserved\\/protected or production host/i.test(String(err));
      }
      let blockedRedirect = false;
      try {
        await fetch(\`\${env.OMNI_UPSTREAM_URL}/redirect-trap\`);
      } catch (err) {
        blockedRedirect = err instanceof TypeError;
      }
      if (!blockedUnapproved || !blockedReserved || !blockedRedirect) {
        throw new Error(\`Worker guard probe failed: \${JSON.stringify({ blockedUnapproved, blockedReserved, blockedRedirect })}\`);
      }
    }
    return realWorker.fetch(request, env, ctx);
  },
};
`,
    "utf8",
  );

  try {
    // 1. Positive Worker route run: preflights + full Worker routing succeed while internal unapproved/redirect fetches fail closed
    await main([
      "--worker-path",
      probeWorkerPath,
      "--primary-url",
      primary.url,
      "--omni-url",
      omniWithRedirectTrapRoute.url,
      "--warmup",
      "1",
      "--iterations",
      "1",
      "--json-out",
      jsonOutPositive,
    ]);
    assert.equal(globalThis.fetch, originalFetch);
    assert.equal(trapRequests.length, 0);
    assert.ok(fs.existsSync(jsonOutPositive));
    const report = JSON.parse(fs.readFileSync(jsonOutPositive, "utf8"));
    assert.equal(report.checks.length, 5);
    assert.ok(report.checks.every((c) => c.ok === true));

    // 2. Real worker.js route run: preflights succeed (200), then Worker's upstream POST /v1/systemone 302 redirect is blocked
    await assert.rejects(
      main([
        "--primary-url",
        primary.url,
        "--omni-url",
        omniRouteRedirect.url,
        "--warmup",
        "1",
        "--iterations",
        "1",
        "--json-out",
        jsonOutRedirectFail,
      ]),
      (err) => err instanceof assert.AssertionError || /failed/i.test(String(err)),
    );
    assert.equal(globalThis.fetch, originalFetch);
    assert.equal(trapRequests.length, 0);
    assert.equal(fs.existsSync(jsonOutRedirectFail), false);
    assert.ok(omniRouteRedirect.allRequests.some((r) => r.method === "GET" && r.path === "/health"));
    assert.ok(omniRouteRedirect.allRequests.some((r) => r.method === "POST" && r.path === "/v1/systemone"));
  } finally {
    globalThis.fetch = originalFetch;
    await primary.close();
    await omniWithRedirectTrapRoute.close();
    await omniRouteRedirect.close();
    await new Promise((r) => trapServer.close(r));
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});

test("main() restores globalThis.fetch when initialization throws during Worker import or proxy startup", async () => {
  const originalFetch = globalThis.fetch;
  const hadCaches = Object.prototype.hasOwnProperty.call(globalThis, "caches");
  const originalCaches = globalThis.caches;
  const primary = await makeMockUpstream("herb-150m");
  const omni = await makeMockUpstream("herb-omni");
  const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), "leverc-init-fail-test-"));
  const throwingWorkerPath = path.join(tmpDir, "throwing_worker.mjs");
  const missingFetchWorkerPath = path.join(tmpDir, "missing_fetch_worker.mjs");
  fs.writeFileSync(throwingWorkerPath, 'throw new Error("simulated worker import failure");\n', "utf8");
  fs.writeFileSync(missingFetchWorkerPath, "export default {};\n", "utf8");

  try {
    // 1. Worker ESM import throws after globalThis.fetch was wrapped
    await assert.rejects(
      main(["--worker-path", throwingWorkerPath, "--primary-url", primary.url, "--omni-url", omni.url]),
      /simulated worker import failure/,
    );
    assert.equal(globalThis.fetch, originalFetch);

    // 2. Worker module missing default.fetch throws after import
    await assert.rejects(
      main(["--worker-path", missingFetchWorkerPath, "--primary-url", primary.url, "--omni-url", omni.url]),
      /missing default\.fetch/,
    );
    assert.equal(globalThis.fetch, originalFetch);

    // 3. Proxy startup throws after globalThis.fetch was wrapped and Worker imported
    let observedFetchNameDuringStartup = "";
    await assert.rejects(
      main(["--primary-url", primary.url, "--omni-url", omni.url], {
        startProxy: async () => {
          observedFetchNameDuringStartup = globalThis.fetch.name;
          throw new Error("simulated proxy startup failure");
        },
      }),
      /simulated proxy startup failure/,
    );
    assert.equal(observedFetchNameDuringStartup, "guardedStagingFetch");
    assert.equal(globalThis.fetch, originalFetch);
    assert.equal(Object.prototype.hasOwnProperty.call(globalThis, "caches"), hadCaches);
    if (hadCaches) {
      assert.equal(globalThis.caches, originalCaches);
    }
  } finally {
    globalThis.fetch = originalFetch;
    await primary.close();
    await omni.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
