const fs = require('fs');
const path = require('path');

const RESOURCE_NAME = GetCurrentResourceName();
const RESOURCE_PATH = GetResourcePath(RESOURCE_NAME);
// Write inside the resource directory to satisfy FXServer Enhanced Node fs.write sandbox
const OUTPUT_ROOT = path.join(RESOURCE_PATH, 'output');

const CAPTURE_OPTIONS = {
  encoding: 'webp',
  quality: 0.92,
  maxWidth: 768,
  maxHeight: 768,
};

const nextIdByGender = {};

function ensureDir(dirPath) {
  fs.mkdirSync(dirPath, { recursive: true });
}

function getNextSampleId(gender) {
  const genderDir = path.join(OUTPUT_ROOT, gender);
  ensureDir(genderDir);

  if (typeof nextIdByGender[gender] !== 'number') {
    let maxNum = 0;
    for (const file of fs.readdirSync(genderDir)) {
      const m = /^(\d+)\.json$/.exec(file);
      if (m) {
        const n = parseInt(m[1], 10);
        if (n > maxNum) maxNum = n;
      }
    }
    nextIdByGender[gender] = maxNum + 1;
  }

  const num = nextIdByGender[gender];
  nextIdByGender[gender] = num + 1;
  return String(num).padStart(6, '0');
}

function toImageBuffer(data) {
  if (!data) return null;
  if (Buffer.isBuffer(data)) return data;
  if (data instanceof Uint8Array || Array.isArray(data)) return Buffer.from(data);
  if (typeof data === 'object' && Array.isArray(data.data)) return Buffer.from(data.data);
  if (typeof data === 'string') {
    const commaIdx = data.indexOf(',');
    const b64 = commaIdx >= 0 ? data.slice(commaIdx + 1) : data;
    return Buffer.from(b64, 'base64');
  }
  return null;
}

function writeAtomic(filePath, content) {
  const tmpPath = `${filePath}.tmp`;
  fs.writeFileSync(tmpPath, content);
  fs.renameSync(tmpPath, filePath);
}

ensureDir(OUTPUT_ROOT);
console.log(`[FaceForge] Collector server ready. Output root: ${OUTPUT_ROOT}`);

onNet('faceforge:requestApply', (fileName) => {
  const src = global.source;
  const safeName =
    typeof fileName === 'string' && /^[a-z0-9_\-.]+$/i.test(fileName)
      ? (fileName.endsWith('.json') ? fileName : `${fileName}.json`)
      : 'apply.json';
  const filePath = path.join(OUTPUT_ROOT, safeName);

  try {
    if (!fs.existsSync(filePath)) {
      emitNet('faceforge:applyParams', src, { ok: false, error: `File not found: ${filePath}` });
      return;
    }
    const raw = fs.readFileSync(filePath, 'utf8');
    const params = JSON.parse(raw);
    emitNet('faceforge:applyParams', src, { ok: true, file: safeName, params });
  } catch (err) {
    console.error('[FaceForge] requestApply error:', err);
    emitNet('faceforge:applyParams', src, { ok: false, error: String(err) });
  }
});

onNet('faceforge:smokeShot', () => {
  const src = global.source;
  ensureDir(OUTPUT_ROOT);

  try {
    exports.screencapture.serverCapture(
      src,
      CAPTURE_OPTIONS,
      (data) => {
        try {
          const buf = toImageBuffer(data);
          if (!buf || buf.length < 1024) {
            const detail = `type=${typeof data}, ctor=${data && data.constructor ? data.constructor.name : 'none'}, len=${buf ? buf.length : 0}`;
            const msg = `Empty or invalid screenshot buffer (${detail})`;
            console.error(`[FaceForge] Smoke shot failed: ${msg}`);
            emitNet('faceforge:smokeShotDone', src, { ok: false, error: msg });
            return;
          }

          const outPath = path.join(OUTPUT_ROOT, `smoke_test.${CAPTURE_OPTIONS.encoding}`);
          writeAtomic(outPath, buf);
          console.log(`[FaceForge] Smoke shot saved: ${outPath} (${buf.length} bytes)`);
          emitNet('faceforge:smokeShotDone', src, { ok: true, bytes: buf.length, path: outPath });
        } catch (err) {
          console.error('[FaceForge] Smoke shot write error:', err);
          emitNet('faceforge:smokeShotDone', src, { ok: false, error: String(err) });
        }
      },
      'base64',
    );
  } catch (err) {
    console.error('[FaceForge] Smoke shot export error:', err);
    emitNet('faceforge:smokeShotDone', src, { ok: false, error: String(err) });
  }
});

onNet('faceforge:warmupShot', (reqId) => {
  const src = global.source;
  try {
    exports.screencapture.serverCapture(
      src,
      CAPTURE_OPTIONS,
      () => {
        emitNet('faceforge:captureDone', src, { reqId, ok: true, warmup: true });
      },
      'base64',
    );
  } catch (err) {
    emitNet('faceforge:captureDone', src, { reqId, ok: false, error: String(err) });
  }
});

onNet('faceforge:captureSample', (reqId, sample) => {
  const src = global.source;
  const gender = sample && sample.gender === 'female' ? 'female' : 'male';
  const rawSubdir = sample && typeof sample.subdir === 'string' ? sample.subdir : gender;
  const subdir = /^[a-z0-9_]+$/i.test(rawSubdir) ? rawSubdir : gender;
  const targetDir = path.join(OUTPUT_ROOT, subdir);
  ensureDir(targetDir);

  try {
    exports.screencapture.serverCapture(
      src,
      CAPTURE_OPTIONS,
      (data) => {
        try {
          const buf = toImageBuffer(data);
          if (!buf || buf.length < 1024) {
            const detail = `type=${typeof data}, ctor=${data && data.constructor ? data.constructor.name : 'none'}, len=${buf ? buf.length : 0}`;
            const msg = `Empty or invalid screenshot buffer (${detail})`;
            console.error(`[FaceForge] Capture failed: ${msg}`);
            emitNet('faceforge:captureDone', src, { reqId, ok: false, error: msg });
            return;
          }

          const rawCustomId = sample && typeof sample.custom_id === 'string' ? sample.custom_id : '';
          const id = /^[a-z0-9_]+$/i.test(rawCustomId) ? rawCustomId : getNextSampleId(subdir);
          const ext = CAPTURE_OPTIONS.encoding;
          const imgName = `${id}.${ext}`;
          const imgPath = path.join(targetDir, imgName);
          const jsonPath = path.join(targetDir, `${id}.json`);

          const record = {
            schema_version: sample.schema_version || 1,
            id,
            image_file: imgName,
            gender,
            model: sample.model,
            father: sample.father,
            mother: sample.mother,
            shape_mix: sample.shape_mix,
            skin_mix: sample.skin_mix,
            face_features: sample.face_features,
            camera: sample.camera,
            timestamp: new Date().toISOString(),
          };
          if (sample && sample.parent_role) {
            record.parent_role = sample.parent_role;
          }

          writeAtomic(imgPath, buf);
          writeAtomic(jsonPath, JSON.stringify(record, null, 2));

          emitNet('faceforge:captureDone', src, { reqId, ok: true, id, bytes: buf.length });
        } catch (err) {
          console.error('[FaceForge] Capture write error:', err);
          emitNet('faceforge:captureDone', src, { reqId, ok: false, error: String(err) });
        }
      },
      'base64',
    );
  } catch (err) {
    console.error('[FaceForge] Capture export error:', err);
    emitNet('faceforge:captureDone', src, { reqId, ok: false, error: String(err) });
  }
});

// ============================================================================
// Python <-> FiveM Batch Render Bridge (for true-engine evaluation & optimization)
// ============================================================================
const BRIDGE_DIR = path.join(OUTPUT_ROOT, 'bridge');
const BRIDGE_REQ_PATH = path.join(BRIDGE_DIR, 'request.json');
const BRIDGE_READY_PATH = path.join(BRIDGE_DIR, 'ready.json');

let bridgeClientSrc = null;
let bridgeBusy = false;
let lastBridgeBatchId = null;

function removeFileSafe(filePath) {
  try {
    if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
  } catch (_) {}
}

onNet('faceforge:bridgeRegister', (payload) => {
  const src = global.source;
  ensureDir(BRIDGE_DIR);
  const meta =
    payload && typeof payload === 'object'
      ? payload
      : { gender: typeof payload === 'string' ? payload : 'male' };
  const gender = meta.gender || 'male';
  bridgeClientSrc = src;
  bridgeBusy = false;
  lastBridgeBatchId = null;
  removeFileSafe(BRIDGE_REQ_PATH);
  writeAtomic(
    BRIDGE_READY_PATH,
    JSON.stringify(
      {
        ready: true,
        src,
        gender,
        num_hair: meta.num_hair || null,
        num_beards: meta.num_beards || null,
        num_eyebrows: meta.num_eyebrows || null,
        timestamp: new Date().toISOString(),
      },
      null,
      2,
    ),
  );
  console.log(
    `[FaceForge] Bridge registered by client ${src} (gender=${gender}, hair=${meta.num_hair || '?'}, beards=${meta.num_beards || '?'}, brows=${meta.num_eyebrows || '?'}). Listening at ${BRIDGE_DIR}`,
  );
});

onNet('faceforge:bridgeUnregister', () => {
  if (global.source === bridgeClientSrc) {
    bridgeClientSrc = null;
    bridgeBusy = false;
    removeFileSafe(BRIDGE_READY_PATH);
    console.log('[FaceForge] Bridge unregistered.');
  }
});

on('playerDropped', () => {
  if (global.source === bridgeClientSrc) {
    bridgeClientSrc = null;
    bridgeBusy = false;
    removeFileSafe(BRIDGE_READY_PATH);
    console.log('[FaceForge] Bridge client dropped; bridge cleared.');
  }
});

onNet('faceforge:bridgeCaptureSample', (reqId, batchId, itemId) => {
  const src = global.source;
  const safeBatch = /^[a-z0-9_\-]+$/i.test(String(batchId || '')) ? String(batchId) : 'default';
  const safeItem = /^[a-z0-9_\-]+$/i.test(String(itemId || '')) ? String(itemId) : '000';
  const targetDir = path.join(BRIDGE_DIR, safeBatch);
  ensureDir(targetDir);

  try {
    exports.screencapture.serverCapture(
      src,
      CAPTURE_OPTIONS,
      (data) => {
        try {
          const buf = toImageBuffer(data);
          if (!buf || buf.length < 1024) {
            emitNet('faceforge:captureDone', src, { reqId, ok: false, error: 'Empty bridge screenshot buffer' });
            return;
          }
          const imgPath = path.join(targetDir, `${safeItem}.${CAPTURE_OPTIONS.encoding}`);
          writeAtomic(imgPath, buf);
          emitNet('faceforge:captureDone', src, { reqId, ok: true, id: safeItem, bytes: buf.length });
        } catch (err) {
          emitNet('faceforge:captureDone', src, { reqId, ok: false, error: String(err) });
        }
      },
      'base64',
    );
  } catch (err) {
    emitNet('faceforge:captureDone', src, { reqId, ok: false, error: String(err) });
  }
});

onNet('faceforge:bridgeBatchDone', (summary) => {
  bridgeBusy = false;
  if (!summary || !summary.batch_id) return;
  const safeBatch = /^[a-z0-9_\-]+$/i.test(String(summary.batch_id)) ? String(summary.batch_id) : 'default';
  const targetDir = path.join(BRIDGE_DIR, safeBatch);
  ensureDir(targetDir);
  writeAtomic(
    path.join(targetDir, 'done.json'),
    JSON.stringify({ ...summary, timestamp: new Date().toISOString() }, null, 2),
  );
  console.log(
    `[FaceForge] Bridge batch ${safeBatch} done: ok=${summary.ok}/${summary.total} in ${(summary.elapsed_sec || 0).toFixed(1)}s`,
  );
});

setInterval(() => {
  if (bridgeClientSrc === null || bridgeBusy) return;
  if (!fs.existsSync(BRIDGE_REQ_PATH)) return;
  try {
    const raw = fs.readFileSync(BRIDGE_REQ_PATH, 'utf8');
    const req = JSON.parse(raw);
    if (!req || !req.batch_id || !Array.isArray(req.items) || req.items.length === 0) return;
    if (req.batch_id === lastBridgeBatchId) return;

    bridgeBusy = true;
    lastBridgeBatchId = req.batch_id;
    removeFileSafe(BRIDGE_REQ_PATH);
    console.log(`[FaceForge] Dispatching bridge batch ${req.batch_id} (${req.items.length} items) to client ${bridgeClientSrc}`);
    emitNet('faceforge:bridgeRunBatch', bridgeClientSrc, req);
  } catch (err) {
    // Ignore transient half-written file (Python uses atomic rename, but guard anyway)
    console.error('[FaceForge] Bridge request read error:', err);
  }
}, 120);
