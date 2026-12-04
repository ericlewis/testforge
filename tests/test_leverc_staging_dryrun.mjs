import assert from "node:assert/strict";
import { execFile } from "node:child_process";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import test from "node:test";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);

function makeMockUpstream(expectedModel, extraHealth = {}, answersFactory = null) {
  const seen = [];
  const server = http.createServer(async (req, res) => {
    const url = req.url || "/";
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
    if (ct.includes("application/json")) {
      const parsed = JSON.parse(bodyBuf.toString("utf8"));
      modelInBody = parsed.model || null;
    } else if (ct.startsWith("multipart/form-data")) {
      const reqResp = await new Response(bodyBuf, { headers: req.headers }).formData();
      const rp = reqResp.get("request");
      const parsed = JSON.parse(typeof rp === "string" ? rp : await rp.text());
      modelInBody = parsed.model || null;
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
      ? answersFactory(url)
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
  } finally {
    await primary.close();
    await omni.close();
    fs.rmSync(tmpDir, { recursive: true, force: true });
  }
});
