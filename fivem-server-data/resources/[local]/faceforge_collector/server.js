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
